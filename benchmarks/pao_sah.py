"""Current of a long transistor against the exact integral of Pao and Sah (1966).

The integral only has the channel, so two lengths are simulated: the difference between their
resistances does not have the source and the drain.
"""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

import opentcad as tcad
from opentcad.physics import CHARGE, VACUUM

DOPING, OXIDE, WORK, MOBILITY = 1e17, 5.0, 4.4, 1000.0
LENGTHS = (4000.0, 8000.0)
GATE = np.array([0.3, 0.5, 0.7, 1.0, 1.5, 2.0])
SILICON = tcad.Silicon(
    narrowing=False,
    lifetimes=(1e9, 1e9),
    mobility=tcad.Mobility(surface=False, saturation=False, constant=(MOBILITY, 400)),
)


def charge(gate, split):
    """Return the electrons below each cm2 of the gate, in C, where the channel is at a voltage."""
    thermal, inside = SILICON.thermal, 11.7 * VACUUM
    fermi = thermal * np.log(DOPING / float(SILICON.intrinsic(0)))
    flat = WORK - SILICON.middle - fermi

    def field(bend):
        """Field where the bands go down by this voltage."""
        few = np.exp(-(2 * fermi + split) / thermal)
        square = thermal * np.expm1(-bend / thermal) + bend
        square += few * (thermal * np.expm1(bend / thermal) - bend)
        return np.sqrt(2 * CHARGE * DOPING / inside * max(square, 0))

    ratio = inside * OXIDE * 1e-7 / (3.9 * VACUUM)
    top = brentq(lambda bend: gate - flat - bend - ratio * field(bend), 1e-9, 5)

    def slice_(bend):
        return DOPING * np.exp((bend - 2 * fermi - split) / thermal) / field(bend)

    begin = fermi / 2
    return CHARGE * quad(slice_, begin, top, points=[max(begin, top - 0.25)], limit=400)[0]


def pao_sah(gate, drain, length):
    """Return the current of a transistor in A for each um of width."""
    total = quad(lambda split: charge(gate, split), 0, drain, limit=100)[0]
    return MOBILITY / (length * 1e-7) * total * 1e-4


def main():
    for drain in (0.05, 1.0):
        currents = []
        for length in LENGTHS:
            device = tcad.mosfet(length, OXIDE, WORK, silicon=SILICON)
            currents.append(tcad.sweep(device, gate=GATE, drain=drain).current["drain"])
        found = 1 / (1 / currents[1] - 1 / currents[0])
        for gate, one in zip(GATE, found, strict=True):
            exact = pao_sah(gate, drain, LENGTHS[1] - LENGTHS[0])
            print(
                f"drain {drain} V, gate {gate} V: opentcad {one:.4e},"
                f" exact {exact:.4e} A/um, {100 * (one / exact - 1):+.2f} %",
                flush=True,
            )


if __name__ == "__main__":
    main()
