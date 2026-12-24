"""Devices made of rectangles: their materials, doping and contacts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from .physics import Silicon

Array = NDArray[np.float64]
Span = tuple[float, float]
EVERYWHERE = (-np.inf, np.inf)


@dataclass(frozen=True)
class Box:
    """A rectangle of silicon or, with a permittivity, of an insulator. The lengths are in nm."""

    x: Span
    y: Span
    permittivity: float | None = None


@dataclass(frozen=True)
class Doping:
    """Impurities in a rectangle, in 1/cm3: donors are positive and acceptors are negative.

    ``spread`` is the length in nm at which the doping outside of the rectangle falls to 1/e, as a
    Gaussian. With 0 the edges are sharp.
    """

    density: float
    x: Span = EVERYWHERE
    y: Span = EVERYWHERE
    spread: float = 0.0

    def __call__(self, x: Array, y: Array) -> Array:
        """Return the doping at each point."""
        away = np.hypot(
            np.maximum(0, np.maximum(self.x[0] - x, x - self.x[1])),
            np.maximum(0, np.maximum(self.y[0] - y, y - self.y[1])),
        )
        if self.spread > 0:
            return np.asarray(self.density * np.exp(-((away / self.spread) ** 2)))
        return np.where(away > 0, 0.0, self.density)


@dataclass(frozen=True)
class Contact:
    """A metal on a line. On an insulator it is a gate, and it needs a work function in eV."""

    x: Span | float
    y: Span | float
    work_function: float | None = None


def lines(edges: Sequence[float], fine: Mapping[float, float], growth: float = 0.18) -> Array:
    """Make the lines of a grid between the edges, in nm.

    ``fine`` has the distance between lines at some places. Away from them it grows with this
    slope.

    >>> lines([0, 10], {0: 1}, growth=0.5).round(1)
    array([ 0. ,  1.1,  2.9,  5.7, 10. ])
    """
    places = [np.array([float(edges[0])])]
    for begin, end in pairwise(edges):
        dense = np.linspace(begin, end, 20_001)
        size = np.min([h + growth * np.abs(dense - at) for at, h in fine.items()], axis=0)
        count = np.concatenate([[0], np.cumsum((1 / size[1:] + 1 / size[:-1]) / 2)])
        count *= dense[1] - dense[0]
        parts = max(1, int(np.ceil(count[-1] - 1e-9)))
        new = np.interp(np.linspace(0, count[-1], parts + 1), count, dense)
        new[-1] = end
        places.append(new[1:])
    return np.concatenate(places)


@dataclass(frozen=True, eq=False)
class Device:
    """A semiconductor device in two dimensions.

    ``x`` and ``y`` are the lines of the grid in nm, and y goes down into the silicon. Each edge of
    a box, of a sharp doping and of a contact needs a line. ``boxes`` go one over the other: the
    last one wins.
    """

    x: Array
    y: Array
    boxes: Sequence[Box]
    doping: Sequence[Doping]
    contacts: Mapping[str, Contact]
    silicon: Silicon = field(default_factory=Silicon)

    def __post_init__(self) -> None:
        """Check the lines and the contacts."""
        for name in ("x", "y"):
            grid = np.asarray(getattr(self, name), dtype=float)
            object.__setattr__(self, name, grid)
            if grid.ndim != 1 or len(grid) < 2 or np.any(np.diff(grid) <= 0):
                raise ValueError(
                    f"the lines of {name} have to grow, and they have to be at least 2"
                )
            for part in (*self.boxes, *self.doping, *self.contacts.values()):
                if isinstance(part, Doping) and part.spread > 0:
                    continue
                for edge in np.atleast_1d(getattr(part, name)):
                    if grid[0] < edge < grid[-1] and np.abs(grid - edge).min() > 1e-9:
                        kind = type(part).__name__.lower()
                        raise ValueError(
                            f"the {kind} has an edge in {name} = {edge:g} without a line"
                        )
        if not self.contacts:
            raise ValueError("a device needs at least one contact")

    @property
    def shape(self) -> tuple[int, int]:
        """Number of lines in y and in x: the shape of the maps of a solution."""
        return len(self.y), len(self.x)


def mosfet(
    length: float = 180.0,
    oxide: float = 3.5,
    work_function: float = 4.1,
    *,
    substrate: float = 1e17,
    source: float = 5e18,
    junction: float = 70.0,
    contact: float = 200.0,
    spacer: float = 0.0,
    depth: float = 500.0,
    spread: float = 0.0,
    kind: str = "n",
    mesh: float = 1.0,
    silicon: Silicon | None = None,
) -> Device:
    """Make a transistor with a gate over the silicon. The lengths are in nm.

    ``length`` is the one of the channel, ``oxide`` the thickness below the gate, ``junction`` the
    depth of the source and the drain, and ``contact`` their size. The metal of the source and the
    drain begins at a distance ``spacer`` from the gate. ``substrate`` and ``source`` are the doping
    in 1/cm3. A smaller ``mesh`` gives a finer grid.

    The contacts are ``gate``, ``source``, ``drain`` and ``bulk``.
    """
    if kind not in ("n", "p"):
        raise ValueError("the kind of a transistor is n or p")
    if min(length, oxide, junction, contact, substrate, source, mesh) <= 0 or junction >= depth:
        raise ValueError("the sizes and the doping have to be positive, and the junction inside")
    if not 0 <= spacer < contact:
        raise ValueError("the spacer has to be smaller than the contact")
    sign = 1 if kind == "n" else -1
    end, total = contact + length, 2 * contact + length
    middle = min(6 * mesh, length / 8)
    side = min(1.2 * mesh, length / 20)
    edges = sorted({0.0, contact - spacer, contact, end, end + spacer, total})
    x = lines(edges, {contact: side, contact + length / 2: middle, end: side})
    below = lines([0, junction, depth], {0: 0.25 * mesh, junction: 3 * mesh})
    above = np.linspace(-oxide, 0, max(3, round(4 / mesh)) + 1)
    return Device(
        x=x,
        y=np.concatenate([above[:-1], below]),
        boxes=[Box((0, total), (0, depth)), Box((contact, end), (-oxide, 0), 3.9)],
        doping=[
            Doping(-sign * substrate),
            Doping(sign * source, (0, contact), (0, junction), spread),
            Doping(sign * source, (end, total), (0, junction), spread),
        ],
        contacts={
            "gate": Contact((contact, end), -oxide, work_function),
            "source": Contact((0, contact - spacer), 0),
            "drain": Contact((end + spacer, total), 0),
            "bulk": Contact((0, total), depth),
        },
        silicon=silicon or Silicon(),
    )
