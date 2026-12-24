"""The same transistor in DEVSIM, another open simulator (J. E. Sanchez, JOSS 7, 3898, 2022).

Both programs use the same grid, a constant mobility and no change of the gap. DEVSIM is not a
dependency of opentcad: ``uv run --with devsim python benchmarks/devsim_mosfet.py``. In Windows it
also needs ``--with mkl``.
"""

import contextlib
import io

import numpy as np

import opentcad as tcad
from opentcad.simulate import _System

LENGTHS = (180, 60)
GATE = (0.0, 0.4, 0.8, 1.2)
DRAIN = (0.05, 1.2)
MOBILITY = (400.0, 200.0)
LIFETIMES = (1e-7, 1e-7)
SILICON = tcad.Silicon(
    narrowing=False,
    lifetimes=LIFETIMES,
    mobility=tcad.Mobility(surface=False, saturation=False, constant=MOBILITY),
)
NAMES = ("gate", "source", "drain", "bulk")


def other(device, gate_work):
    """Return the drain currents of DEVSIM for the voltages of the table."""
    import devsim as ds
    from devsim.python_packages import simple_physics as physics
    from devsim.python_packages.model_create import CreateNodeModel, CreateSolution

    name = f"mos{len(ds.get_device_list())}"
    ds.create_2d_mesh(mesh=name)
    # DEVSIM needs something at the other side of each contact: four empty regions.
    tall = np.concatenate([[device.y[0] - 1], device.y, [device.y[-1] + 1]])
    for axis, grid in (("x", device.x), ("y", tall)):
        for place in grid:
            ds.add_2d_mesh_line(mesh=name, dir=axis, pos=place * 1e-7, ps=1.0)
    end, down, top = (1e-7 * value for value in (device.x[-1], device.y[-1], device.y[0]))
    box = device.boxes[1]
    left, right = (1e-7 * value for value in box.x)
    small = 1e-10
    for region, limits in (
        ("above", {"xl": left, "xh": right, "yl": top - 1e-7, "yh": top}),
        ("aside", {"xl": 0, "xh": left, "yl": top, "yh": 0}),
        ("other", {"xl": right, "xh": end, "yl": top, "yh": 0}),
        ("below", {"xl": 0, "xh": end, "yl": down, "yh": down + 1e-7}),
    ):
        ds.add_2d_region(mesh=name, material="gas", region=region, **limits)
    for region, material, limits in (
        ("bulk", "Si", {"xl": 0, "xh": end, "yl": 0, "yh": down}),
        ("oxide", "Ox", {"xl": left, "xh": right, "yl": top, "yh": 0}),
    ):
        ds.add_2d_region(mesh=name, material=material, region=region, **limits)
    ds.add_2d_interface(mesh=name, name="surface", region0="bulk", region1="oxide")
    for contact, region, x, y in (
        ("gate", "oxide", (left, right), top),
        ("source", "bulk", (0, left - 20e-7), 0),
        ("drain", "bulk", (right + 20e-7, end), 0),
        ("bulk", "bulk", (0, end), down),
    ):
        limits = {"xl": x[0] - small, "xh": x[1] + small, "yl": y - small, "yh": y + small}
        ds.add_2d_contact(mesh=name, name=contact, region=region, material="metal", **limits)
    ds.finalize_mesh(mesh=name)
    ds.create_device(mesh=name, device=name)

    physics.SetOxideParameters(name, "oxide", 300)
    physics.SetSiliconParameters(name, "bulk", 300)
    intrinsic = float(SILICON.intrinsic(0.0))
    permittivity = 8.8541878128e-14
    for key, value in {
        "Permittivity": SILICON.permittivity * permittivity,
        "ElectronCharge": 1.602176634e-19,
        "n_i": intrinsic,
        "n1": intrinsic,
        "p1": intrinsic,
        "V_t": SILICON.thermal,
        "mu_n": MOBILITY[0],
        "mu_p": MOBILITY[1],
    }.items():
        ds.set_parameter(device=name, region="bulk", name=key, value=value)
    ds.set_parameter(device=name, region="oxide", name="Permittivity", value=3.9 * permittivity)
    # The doping of a node is the mean of the cells around it, as in opentcad.
    system = _System(device)
    places = np.meshgrid(device.x * 1e-7, device.y * 1e-7)
    keys = np.round(np.stack([place.ravel() for place in places], 1) * 1e12).astype(np.int64)
    volume = np.where(system.inside, system.volume, 1)
    table = {tuple(key): k for k, key in enumerate(keys)}
    x, y = (ds.get_node_model_values(device=name, region="bulk", name=axis) for axis in "xy")
    nodes = [
        table[tuple(key)]
        for key in np.round(np.stack([np.array(x), np.array(y)], 1) * 1e12).astype(np.int64)
    ]
    CreateSolution(name, "bulk", "NetDoping")
    net = (system.net / volume)[nodes]
    ds.set_node_values(device=name, region="bulk", name="NetDoping", values=net.tolist())
    for carrier, letter in enumerate("np"):
        ds.set_parameter(device=name, region="bulk", name=f"tau{letter}", value=0.0)
        CreateSolution(name, "bulk", f"life{letter}")
        values = system.lifetimes[carrier][nodes].tolist()
        ds.set_node_values(device=name, region="bulk", name=f"life{letter}", values=values)
    for region in ("bulk", "oxide"):
        CreateSolution(name, region, "Potential")
    physics.CreateSiliconPotentialOnly(name, "bulk")
    physics.CreateOxidePotentialOnly(name, "oxide", "log_damp")
    for contact in NAMES:
        ds.set_parameter(device=name, name=physics.GetContactBiasName(contact), value=0.0)
        if contact == "gate":
            physics.CreateOxideContact(name, "oxide", contact)
        else:
            physics.CreateSiliconPotentialOnlyContact(name, "bulk", contact)
    physics.CreateSiliconOxideInterface(name, "surface")

    def solve():
        ds.solve(type="dc", absolute_error=1e10, relative_error=1e-8, maximum_iterations=100)

    offset = gate_work - SILICON.middle
    ds.set_parameter(device=name, name=physics.GetContactBiasName("gate"), value=-offset)
    solve()
    for carrier in ("Electrons", "Holes"):
        CreateSolution(name, "bulk", carrier)
        ds.set_node_values(
            device=name, region="bulk", name=carrier, init_from=f"Intrinsic{carrier}"
        )
    physics.CreateSiliconDriftDiffusion(name, "bulk")
    rate = "(Electrons*Holes - n_i^2)/(lifep*(Electrons + n1) + lifen*(Holes + p1))"
    for model, sign in (("USRH", ""), ("ElectronGeneration", "-"), ("HoleGeneration", "+")):
        text = f"{sign}ElectronCharge*({rate})" if sign else rate
        CreateNodeModel(name, "bulk", model, text)
        for carrier in ("Electrons", "Holes"):
            CreateNodeModel(name, "bulk", f"{model}:{carrier}", f"diff({text}, {carrier})")
    for contact in NAMES[1:]:
        physics.CreateSiliconDriftDiffusionAtContact(name, "bulk", contact)
    solve()

    now = {"gate": 0.0, "drain": 0.0}

    def go(contact, goal):
        shift = offset if contact == "gate" else 0.0
        while abs(goal - now[contact]) > 1e-12:
            now[contact] += float(np.clip(goal - now[contact], -0.1, 0.1))
            bias = physics.GetContactBiasName(contact)
            ds.set_parameter(device=name, name=bias, value=now[contact] - shift)
            solve()

    found = []
    for drain in DRAIN:
        go("gate", 0.0)
        go("drain", drain)
        for gate in GATE:
            go("gate", gate)
            total = sum(
                ds.get_contact_current(
                    device=name, contact="drain", equation=f"{carrier}ContinuityEquation"
                )
                for carrier in ("Electron", "Hole")
            )
            found.append(1e-4 * total)
    return np.reshape(found, (len(DRAIN), len(GATE)))


def main():
    for length in LENGTHS:
        work = 4.3
        device = tcad.mosfet(
            length=length, work_function=work, spacer=20, silicon=SILICON, mesh=1.5
        )
        with contextlib.redirect_stdout(io.StringIO()):
            known = other(device, work)
        for row, drain in enumerate(DRAIN):
            curve = tcad.sweep(device, gate=GATE, drain=drain)
            for gate, one, two in zip(GATE, curve.current["drain"], known[row], strict=True):
                print(
                    f"length {length} nm, drain {drain} V, gate {gate} V:"
                    f" opentcad {one:.6e}, DEVSIM {two:.6e} A/um, {100 * (one / two - 1):+.4f} %",
                    flush=True,
                )


if __name__ == "__main__":
    main()
