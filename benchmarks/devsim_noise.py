"""The noise of a transistor with the maps of DEVSIM, another open simulator.

Both programs find how much the current of the drain changes when a charge or a carrier appears at
each point. DEVSIM does it for a circuit, and ``opentcad`` for a device. The noise is a sum over
these maps. The grid and the models are the ones of ``devsim_mosfet.py``, and it runs in the same
way.
"""

import contextlib
import io
from unittest.mock import patch

import numpy as np
from devsim_mosfet import SILICON, build, show

import opentcad as tcad
from opentcad._system import AMPERES, System

LENGTHS = (180, 60)
VOLTAGES = ((0.2, 0.05), (0.8, 0.05), (0.8, 0.6), (1.2, 1.2))
TRAPS, HOOGE = 1e17, 1e-5


NAMES = (
    ("white noise", "A2/Hz/um"),
    ("noise of the traps", "A2/Hz/um"),
    ("noise of the mobility", "A2/Hz/um"),
    ("largest step", "A"),
)


def values(state):
    """Return the numbers of the table."""
    traps = tcad.noise(state, "drain", traps=TRAPS)
    hooge = tcad.noise(state, "drain", hooge=HOOGE)
    return traps.white, traps.flicker, hooge.flicker, traps.step.min()


def maps(name, device):
    """Return the maps of DEVSIM in the units and with the signs of ``System.pull``."""
    import devsim as ds

    ds.solve(type="noise", frequency=1.0, output_node="Vdrain.I")
    size = len(device.x)
    result = np.zeros((3, size * len(device.y)))
    for region in ("oxide", "bulk"):
        places = []
        for axis, grid in (("x", device.x), ("y", device.y)):
            found = ds.get_node_model_values(device=name, region=region, name=axis)
            places.append(np.abs(np.array(found)[:, None] * 1e7 - grid).argmin(axis=1))
        nodes = places[1] * size + places[0]
        # The equation of the electrons has the opposite sign in DEVSIM.
        kinds = (("Potential", -1), ("ElectronContinuity", 1), ("HoleContinuity", -1))
        for row, (kind, sign) in enumerate(kinds):
            if region == "bulk" or row == 0:
                model = f"Vdrain.I_{kind}Equation_real"
                found = ds.get_node_model_values(device=name, region=region, name=model)
                result[row, nodes] = sign * AMPERES * np.array(found)
    # In DEVSIM the maps are zero at the contacts: the current goes to the circuit.
    result[1:, System(device).contacts["drain"]] = [[AMPERES], [-AMPERES]]
    return result


def main():
    import devsim as ds

    for length in LENGTHS:
        work = 4.3
        device = tcad.mosfet(
            length=length, work_function=work, spacer=20, silicon=SILICON, mesh=1.5
        )
        with contextlib.redirect_stdout(io.StringIO()):
            name, go = build(device, work, circuit=True)
        for gate, drain in VOLTAGES:
            with contextlib.redirect_stdout(io.StringIO()):
                go("gate", gate)
                go("drain", drain)
                known = maps(name, device)
            state = tcad.solve(device, gate=gate, drain=drain)
            mine = values(state)
            with patch.object(System, "pull", return_value=known):
                other = values(state)
            for (what, unit), one, two in zip(NAMES, mine, other, strict=True):
                show(f"length {length} nm, {gate} and {drain} V, {what}", one, two, unit)
        ds.reset_devsim()  # the next device has the same names


if __name__ == "__main__":
    main()
