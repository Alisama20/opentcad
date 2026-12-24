"""Noise of a device: from the movement of its carriers, its traps and its mobility."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._system import SIDES, Array
from .physics import CHARGE
from .simulate import State, again

# From a sum over the places of a cm of width to the noise for each um.
WIDTH = 1e4
# A full trap makes the carriers slower up to this distance, in nm.
LAYER = 10.0


@dataclass(frozen=True, eq=False)
class Noise:
    """Noise of the current of a contact when the voltages do not change.

    The power is in A2/Hz for each um of width, and it grows with the width as the current does.
    """

    contact: str
    white: float
    """Thermal and shot noise: the same at all the frequencies below the speed of the device."""
    flicker: float
    """The part that falls as 1/f, at 1 Hz."""
    step: Array
    """How much the current changes when one electron stops at each point, in A.

    It does not depend on the width. A map with the shape of the device, also in the oxide."""

    @property
    def corner(self) -> float:
        """Frequency at which both parts are equal, in Hz."""
        return self.flicker / self.white

    def __call__(self, frequency: ArrayLike) -> NDArray[np.float64]:
        """Return the power for each frequency in Hz."""
        return np.asarray(self.white + self.flicker / np.asarray(frequency, dtype=float))


def _mean(one: Array, two: Array) -> Array:
    """Return the logarithmic mean: the difference over the difference of the logarithms."""
    one, two = np.maximum(one, 1e-300), np.maximum(two, 1e-300)
    half = np.log(two / one) / 2
    small = np.abs(half) < 1e-3
    safe = np.where(small, 1.0, half)
    return np.where(small, (one + two) / 2 * (1 - half**2 / 3), (two - one) / 2 / safe)


def noise(
    state: State,
    contact: str,
    *,
    traps: float | Callable[[Array, Array], Array] = 0.0,
    decay: float = 1e8,
    scattering: float = 0.0,
    hooge: float = 0.0,
) -> Noise:
    """Find the noise of the current through a contact on silicon.

    The thermal and the shot noise need no parameter. The 1/f noise has two possible origins:
    electrons that go in and out of traps of the insulators, and changes of the mobility.

    Parameters
    ----------
    state
        The solution of a device with constant voltages.
    contact
        Name of the contact.
    traps
        Density of traps in the insulators near the silicon, in 1/(cm3 eV). It can be a function of
        x and y in nm.
    decay
        How fast the wave of an electron vanishes in the insulator, in 1/cm. The usual value is for
        silicon and its oxide.
    scattering
        How much a full trap also slows the carriers below it down, in V s/C. Usually about 1e4.
    hooge
        Parameter of Hooge for the noise of the mobility. Usually from 1e-6 to 1e-3.

    Examples
    --------
    >>> from opentcad import mosfet, solve
    >>> state = solve(mosfet(mesh=2, work_function=4.3), gate=1, drain=0.05)
    >>> found = noise(state, "drain", traps=1e17)
    >>> bool(1e4 < found.corner < 1e6)
    True
    """
    if min(decay, scattering, hooge) < 0 or decay == 0:
        raise ValueError("the parameters of the noise cannot be negative, and the decay not zero")
    system, inside = again(state)
    if contact not in system.contacts or contact in system.gates:
        names = ", ".join(name for name in system.contacts if name not in system.gates)
        raise ValueError(f"the device has no contact {contact} on silicon: it has {names}")
    pull = system.pull(inside, contact)
    nodes, area = system.nodes, system.wide * system.high
    white = flicker = 0.0
    slower = np.zeros(system.size)
    for carrier, density in enumerate((inside.electrons, inside.holes)):
        back, there, mobility = system.moves(carrier, inside)
        gain = np.array(
            [pull[carrier + 1][nodes[i]] - pull[carrier + 1][nodes[j]] for i, j in SIDES]
        )
        # Each side of a cell is a small resistor with its thermal noise.
        white += 4 * WIDTH * float(np.sum(gain**2 * _mean(back, there)))
        # What the current changes with the logarithm of the mobility of each cell.
        change = np.sum(gain * (there - back), axis=0)
        flicker += hooge * WIDTH * float(np.sum(change**2 / (density[nodes].mean(axis=0) * area)))
        slower += np.bincount(nodes.ravel(), np.tile(change * mobility / 4, 4), system.size)
    # Each pair that appears or disappears in a defect is an independent event.
    time_n, time_p = system.lifetimes
    slow = time_p * (inside.electrons + system.intrinsic) + time_n * (
        inside.holes + system.intrinsic
    )
    pairs = (inside.electrons * inside.holes + system.intrinsic**2) / slow * system.volume
    white += 2 * WIDTH * float(np.sum((pull[1] + pull[2]) ** 2 * pairs))

    x, y = (grid.ravel() for grid in np.meshgrid(state.device.x, state.device.y))
    step = -WIDTH * pull[0]
    border = np.flatnonzero(system.surface)
    amount = np.broadcast_to(
        np.asarray(traps(x[border], y[border]) if callable(traps) else traps, dtype=float),
        border.shape,
    )
    if not (np.isfinite(amount).all() and (amount >= 0).all()):
        raise ValueError("the density of traps cannot be negative")
    if amount.any():
        # A trap takes the carrier that is common near it.
        taken = np.where(inside.electrons >= inside.holes, 1, -1)[border] * step[border]
        length = system.surface[border]
        if scattering:
            silicon = np.flatnonzero(system.inside)
            away = np.hypot(*(one[silicon, None] - one[border] for one in (x, y)))
            close = away.min(axis=1) < LAYER
            below = np.bincount(away.argmin(axis=1)[close], slower[silicon][close], len(border))
            taken = taken - scattering * CHARGE * WIDTH * below / length
        flicker += float(np.sum(taken**2 * amount * length)) * system.thermal / decay / WIDTH
    return Noise(contact, white, flicker, step.reshape(state.device.shape))
