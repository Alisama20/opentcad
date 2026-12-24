"""Noise of long transistors against exact integrals along the channel.

The integrals use the charge of Pao and Sah, as ``pao_sah.py``. They are exact when the channel is
much longer than its ends, so each length is closer. The integral for the traps includes how the
charge of each place follows the oxide.
"""

import sys

import numpy as np
from pao_sah import DOPING, MOBILITY, OXIDE, SILICON, WORK, charge

import opentcad as tcad
from opentcad.physics import CHARGE, VACUUM

LENGTHS = (8000.0, 32000.0)
GATE, DRAIN = (0.4, 0.7, 1.0, 2.0), (0.05, 1.0)
TRAPS, DECAY, HOOGE = 1e17, 1e8, 1e-5
STEP = 1e-3


def exact(gate, drain, current):
    """Return the white noise, the one of the traps and the one of the mobility, in A2/Hz/um.

    The length of the channel is the one that gives this current. The noise of the mobility is only
    known where the channel does not end before the drain.
    """
    place, weight = np.polynomial.legendre.leggauss(40)
    volts, weight = (place + 1) * drain / 2, weight * drain / 2
    middle, less, more = (
        np.array([charge(gate + change, one) for one in volts]) for change in (0, -STEP, STEP)
    )
    current = current * 1e4  # for each cm of width
    length = MOBILITY * np.sum(weight * middle) / current
    energy = CHARGE * SILICON.thermal
    white = 4 * energy * MOBILITY**2 / (length**2 * current) * np.sum(weight * middle**2)
    slope = (more - less) / (2 * STEP)
    capacitance = 3.9 * VACUUM / (OXIDE * 1e-7)
    traps = CHARGE * TRAPS * energy / DECAY / capacitance**2
    traps *= MOBILITY * current / length**2 * np.sum(weight * slope**2 / middle)
    mobility = HOOGE * CHARGE * MOBILITY * current * drain / length**2
    return white * 1e-4, traps * 1e-4, mobility * 1e-4


def main(lengths=LENGTHS):
    for length in lengths:
        device = tcad.mosfet(length, OXIDE, WORK, substrate=DOPING, silicon=SILICON)
        for drain in DRAIN:
            for gate in GATE:
                state = tcad.solve(device, gate=gate, drain=drain)
                known = exact(gate, drain, state.current["drain"])
                first = tcad.noise(state, "drain", traps=TRAPS, decay=DECAY)
                second = tcad.noise(state, "drain", hooge=HOOGE)
                found = (first.white, first.flicker, second.flicker)
                parts = [
                    f"{name} {100 * (one / two - 1):+.2f} %"
                    for name, one, two in zip(
                        ("white", "traps", "mobility"), found, known, strict=True
                    )
                    if name != "mobility" or drain < 0.1
                ]
                print(
                    f"length {length / 1000:.0f} um, drain {drain} V, gate {gate} V:",
                    ", ".join(parts),
                    flush=True,
                )


if __name__ == "__main__":
    main([1000 * float(one) for one in sys.argv[1:]] or LENGTHS)
