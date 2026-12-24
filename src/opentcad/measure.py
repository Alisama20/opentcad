"""Numbers that describe a transistor, from its curves."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


def _curve(voltage: ArrayLike, current: ArrayLike) -> tuple[Array, Array]:
    """Return both lists, in the order of a transistor that turns on."""
    volts, amperes = np.asarray(voltage, dtype=float), np.abs(np.asarray(current, dtype=float))
    if volts.ndim != 1 or volts.shape != amperes.shape or len(volts) < 3:
        raise ValueError("the voltage and the current are lists with the same length, at least 3")
    return volts, amperes


def threshold(voltage: ArrayLike, current: ArrayLike, *, at: float | None = None) -> float:
    """Return the gate voltage at which the transistor turns on, in V.

    It is where the tangent with the largest slope crosses zero. Use it with a small voltage at the
    drain. If ``at`` is a current, it is the voltage for that current.

    >>> threshold([0, 1, 2, 3, 4], [0, 0, 1, 2, 3])
    1.0
    """
    volts, amperes = _curve(voltage, current)
    if at is not None:
        order = np.argsort(amperes)
        if not amperes[order[0]] <= at <= amperes[order[-1]] or amperes[order[0]] <= 0:
            raise ValueError("the curve does not reach that current")
        return float(np.interp(np.log(at), np.log(amperes[order]), volts[order]))
    slope = np.gradient(amperes, volts)
    best = int(np.argmax(np.abs(slope)))
    return float(volts[best] - amperes[best] / slope[best])


def swing(voltage: ArrayLike, current: ArrayLike) -> float:
    """Return the smallest change of the gate voltage that multiplies the current by 10, in V.

    >>> swing([0, 0.1, 0.2], [1e-12, 1e-11, 1e-10])
    0.1
    """
    volts, amperes = _curve(voltage, current)
    return float(1 / np.abs(np.gradient(np.log10(amperes), volts)).max())
