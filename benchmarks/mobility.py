"""Mobility below the gate against the universal curve of the measurements.

The curve is the fit to measured transistors of equation 6.3.7 in C. Hu, *Modern Semiconductor
Devices for Integrated Circuits* (2010), which is from K. Chen et al. (1996).
"""

import numpy as np
from scipy.integrate import trapezoid

import opentcad as tcad
from opentcad.physics import CHARGE, VACUUM

DOPING, OXIDE, DRAIN = 1e17, 5.0, 0.02
LENGTHS = (1000.0, 2000.0)
GATE = np.array([0.8, 1.3, 1.9, 2.5, 3.2])


def universal(field):
    """Return the mobility of the electrons in cm2/(V s) for an effective field in V/cm."""
    return 540 / (1 + (field / 0.9e6) ** 1.85)


def channel(state):
    """Return the charge of the electrons in the middle of the channel, and the effective field."""
    device = state.device
    middle = len(device.x) // 2
    below = device.y >= 0
    electrons = trapezoid(state.electrons[below, middle], device.y[below] * 1e-7) * CHARGE
    metal, surface = state.potential[0, middle], state.potential[below, middle][0]
    total = 3.9 * VACUUM * (metal - surface) / (OXIDE * 1e-7)
    # The mean of the fields above and below the electrons.
    return electrons, (total - electrons / 2) / (11.7 * VACUUM)


def main():
    transistors = [tcad.mosfet(length, OXIDE, substrate=DOPING, source=1e20) for length in LENGTHS]
    currents = np.array(
        [tcad.sweep(one, gate=GATE, drain=DRAIN).current["drain"] for one in transistors]
    )
    resistance = DRAIN * (1 / currents[1] - 1 / currents[0])  # without the source and the drain
    for gate, ohms in zip(GATE, resistance, strict=True):
        charge, field = channel(tcad.solve(transistors[0], gate=gate))
        found = (LENGTHS[1] - LENGTHS[0]) * 1e-3 / (charge * ohms)
        known = universal(field)
        print(
            f"effective field {field / 1e6:.2f} MV/cm: opentcad {found:.0f},"
            f" measured {known:.0f} cm2/(V s), {100 * (found / known - 1):+.0f} %",
            flush=True,
        )


if __name__ == "__main__":
    main()
