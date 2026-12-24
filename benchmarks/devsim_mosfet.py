"""The same transistor in DEVSIM, another open simulator (J. E. Sanchez, JOSS 7, 3898, 2022).

It compares the current, the capacitance of the gate, and the current while the transistor turns on.

Both programs use the same grid, a constant mobility and no change of the gap. DEVSIM is not a
dependency of opentcad: ``uv run --with devsim python benchmarks/devsim_mosfet.py``. In Windows it
also needs ``--with mkl``.
"""

import contextlib
import io

import numpy as np

import opentcad as tcad
from opentcad._system import System

LENGTHS = (180, 60)
GATE = (0.0, 0.4, 0.8, 1.2)
DRAIN = (0.05, 1.2)
RISE, LAST = 20e-12, 30e-12
MOBILITY = (400.0, 200.0)
LIFETIMES = (1e-7, 1e-7)
SILICON = tcad.Silicon(
    narrowing=False,
    lifetimes=LIFETIMES,
    mobility=tcad.Mobility(surface=False, saturation=False, constant=MOBILITY),
)
NAMES = ("gate", "source", "drain", "bulk")


def build(device, gate_work, circuit=False):
    """Make the device in DEVSIM. Return its name, and a function that changes a voltage.

    With ``circuit`` a voltage source of a circuit is at the drain. Its name is ``Vdrain``.
    """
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
    system = System(device)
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
    if circuit:
        ds.circuit_element(name="Vdrain", n1="drain_bias", n2=0, value=0.0, acreal=1.0)
    physics.CreateSiliconPotentialOnly(name, "bulk")
    physics.CreateOxidePotentialOnly(name, "oxide", "log_damp")
    for contact in NAMES:
        joined = circuit and contact == "drain"
        if not joined:  # the circuit gives the voltage
            ds.set_parameter(device=name, name=physics.GetContactBiasName(contact), value=0.0)
        if contact == "gate":
            physics.CreateOxideContact(name, "oxide", contact)
        else:
            physics.CreateSiliconPotentialOnlyContact(name, "bulk", contact, is_circuit=joined)
    physics.CreateSiliconOxideInterface(name, "surface")

    def solve(**how):
        how = {"type": "dc", **how}
        # The current of a circuit without voltage is only rounding.
        error = 1e-6 if circuit else 1e-8
        ds.solve(absolute_error=1e10, relative_error=error, maximum_iterations=100, **how)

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
        joined = circuit and contact == "drain"
        physics.CreateSiliconDriftDiffusionAtContact(name, "bulk", contact, is_circuit=joined)
    solve()

    now = {"gate": 0.0, "drain": 0.0}

    def go(contact, goal, **how):
        shift = offset if contact == "gate" else 0.0
        while True:
            now[contact] += float(np.clip(goal - now[contact], -0.1, 0.1))
            if circuit and contact == "drain":
                ds.circuit_alter(name="Vdrain", value=now[contact])
            else:
                bias = physics.GetContactBiasName(contact)
                ds.set_parameter(device=name, name=bias, value=now[contact] - shift)
            solve(**how)
            if abs(goal - now[contact]) < 1e-12:
                return

    return name, go


def current(name, contact):
    """Return the current of the carriers in A for each um."""
    import devsim as ds

    names = ("ElectronContinuityEquation", "HoleContinuityEquation")
    one = [ds.get_contact_current(device=name, contact=contact, equation=e) for e in names]
    return 1e-4 * sum(one)


def charge(name, contact):
    """Return the charge of the metal in C for each um."""
    import devsim as ds

    return 1e-4 * ds.get_contact_charge(device=name, contact=contact, equation="PotentialEquation")


def constant(name, go):
    """Return the drain currents for the voltages of the table."""
    found = []
    for drain in DRAIN:
        go("gate", 0.0)
        go("drain", drain)
        for gate in GATE:
            go("gate", gate)
            found.append(current(name, "drain"))
    return np.reshape(found, (len(DRAIN), len(GATE)))


def capacitance(name, go, gate, small=1e-3):
    """Return the change of the charge of the gate for one volt at the gate."""
    ends = []
    for sign in (1, -1):
        go("gate", gate + sign * small)
        ends.append(charge(name, "gate"))
    return (ends[0] - ends[1]) / (2 * small)


def turn_on(name, go, step):
    """Return the time and the current of the drain, with a gate that goes from 0 to 1.2 V.

    It is the formula of Euler: its error is proportional to the step.
    """
    go("gate", 0.0)
    go("gate", 0.0, type="transient_dc")
    before, time, found = charge(name, "drain"), [], []
    for k in range(1, round(LAST / step) + 1):
        volts = 1.2 * min(1.0, k * step / RISE)
        go("gate", volts, type="transient_bdf1", tdelta=step, charge_error=1e10)
        after = charge(name, "drain")
        time.append(k * step)
        found.append(current(name, "drain") + (after - before) / step)
        before = after
    return np.array(time), np.array(found)


def main():
    for length in LENGTHS:
        work = 4.3
        device = tcad.mosfet(
            length=length, work_function=work, spacer=20, silicon=SILICON, mesh=1.5
        )
        with contextlib.redirect_stdout(io.StringIO()):
            name, go = build(device, work)
            known = constant(name, go)
        for row, drain in enumerate(DRAIN):
            curve = tcad.sweep(device, gate=GATE, drain=drain)
            for gate, one, two in zip(GATE, curve.current["drain"], known[row], strict=True):
                show(f"length {length} nm, drain {drain} V, gate {gate} V", one, two, "A/um")
        with contextlib.redirect_stdout(io.StringIO()):
            known = [capacitance(name, go, gate) for gate in GATE]
        for gate, two in zip(GATE, known, strict=True):
            small = tcad.small_signal(tcad.solve(device, gate=gate, drain=DRAIN[-1]), 1.0)
            show(
                f"length {length} nm, gate {gate} V", small.capacitance("gate", "gate"), two, "F/um"
            )
    with contextlib.redirect_stdout(io.StringIO()):
        # Two steps, to take out the error that is proportional to the step.
        (time, once), (_, twice) = (turn_on(name, go, step) for step in (0.25e-12, 0.125e-12))
        known = 2 * twice[1::2] - once
    signal = tcad.transient(
        device, LAST, gate=([0, RISE], [0, 1.2]), drain=DRAIN[-1], tolerance=1e-4
    )
    for at in (5e-12, 10e-12, 15e-12, 19e-12, 25e-12):
        one = np.interp(at, signal.time, signal.current["drain"])
        show(f"length {length} nm, at {at * 1e12:.0f} ps", one, np.interp(at, time, known), "A/um")


def show(what, one, two, unit):
    """Print both results."""
    difference = 100 * (one / two - 1)
    print(f"{what}: opentcad {one:.6e}, DEVSIM {two:.6e} {unit}, {difference:+.4f} %", flush=True)


if __name__ == "__main__":
    main()
