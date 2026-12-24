"""The equations of one device on its grid, and their derivatives."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import splu

from ._dual import Dual, bernoulli, log
from .device import Device
from .physics import CHARGE, VACUUM

Array = NDArray[np.float64]
Index = NDArray[np.int_]
Mask = NDArray[np.bool_]
# Corners of a cell that each side joins: two horizontal and two vertical sides.
SIDES = ((0, 1), (2, 3), (0, 2), (1, 3))
# From carriers in each second and cm of width to A for each um.
AMPERES = CHARGE * 1e-4
# Densities below this part of the intrinsic one do not change the mobility, in time.
TINY = 1e-3


class ConvergenceError(RuntimeError):
    """The solver did not find a solution, even with small steps."""


@dataclass(frozen=True, eq=False)
class Inside:
    """The potential, the electrons and the holes at each node."""

    potential: Array
    electrons: Array
    holes: Array


@dataclass(frozen=True, eq=False)
class Past:
    """The derivative in time of a quantity is ``rate`` times its value plus this.

    ``charge`` is the one of the contacts. For a small signal the rate is imaginary.
    """

    rate: Any = 0.0
    electrons: Array | float = 0.0
    holes: Array | float = 0.0
    charge: Array | float = 0.0

    @property
    def least(self) -> float:
        """The smallest density for the mobility, as a part of the intrinsic one.

        In time, a density close to zero can be a little below it.
        """
        return TINY if self.rate and not np.iscomplexobj(self.rate) else 1e-30


@dataclass(frozen=True, eq=False)
class Linear:
    """The equations of a device around a point, without the unknowns inside of it.

    The change of the unknowns is ``change + response @ volts``, and the current through the
    contacts is ``current + conductance @ volts``, where ``volts`` is the change of their voltages.
    """

    change: NDArray[Any]
    response: NDArray[Any]
    current: NDArray[Any]
    conductance: NDArray[Any]


def _gather(index: Index, values: NDArray[Any], size: int) -> NDArray[Any]:
    """Add the values with the same index. They can be complex."""
    if np.iscomplexobj(values):
        real, imaginary = (np.bincount(index, one, size) for one in (values.real, values.imag))
        return np.asarray(real + 1j * imaginary)
    return np.bincount(index, values, size)


def _dissect(left: int, right: int, top: int, bottom: int, columns: int = 0) -> list[int]:
    """Order the nodes of a grid: both halves, and then the line between them (George, 1973)."""
    columns = columns or right  # the first call has all the grid
    if right <= left or bottom <= top:
        return []
    if (right - left) * (bottom - top) <= 12:
        return [
            row * columns + column for row in range(top, bottom) for column in range(left, right)
        ]
    if right - left >= bottom - top:
        middle = (left + right) // 2
        halves = _dissect(left, middle, top, bottom, columns)
        halves += _dissect(middle + 1, right, top, bottom, columns)
        return halves + [row * columns + middle for row in range(top, bottom)]
    middle = (top + bottom) // 2
    halves = _dissect(left, right, top, middle, columns)
    halves += _dissect(left, right, middle + 1, bottom, columns)
    return halves + [middle * columns + column for column in range(left, right)]


class System:
    """The equations of a device on its grid."""

    def __init__(self, device: Device) -> None:
        """Compute what does not depend on the voltages."""
        self.device = device
        silicon = device.silicon
        self.thermal = silicon.thermal
        rows, columns = device.shape
        self.size = size = rows * columns
        first = np.arange(size).reshape(rows, columns)[:-1, :-1].ravel()
        nodes = np.stack([first, first + 1, first + columns, first + columns + 1])
        wide, high = (
            grid.ravel() * 1e-7 for grid in np.meshgrid(np.diff(device.x), np.diff(device.y))
        )
        x, y = (
            grid.ravel()
            for grid in np.meshgrid(
                (device.x[1:] + device.x[:-1]) / 2, (device.y[1:] + device.y[:-1]) / 2
            )
        )
        permittivity = np.zeros(len(x))
        conducts = np.zeros(len(x), bool)
        for box in device.boxes:
            here = (x > box.x[0]) & (x < box.x[1]) & (y > box.y[0]) & (y < box.y[1])
            permittivity[here] = box.permittivity or silicon.permittivity
            conducts[here] = box.permittivity is None
        if not conducts.any():
            raise ValueError("the device has no silicon")

        # The potential is linear, so its matrix is always the same.
        entries: list[Any] = []
        for (i, j), long, across in zip(
            SIDES, (wide, wide, high, high), (high, high, wide, wide), strict=True
        ):
            pull = permittivity * VACUUM / CHARGE * across / 2 / long
            one, two = nodes[i], nodes[j]
            entries += [(one, two, pull), (two, one, pull), (one, one, -pull), (two, two, -pull)]
        where = [np.concatenate(part) for part in zip(*entries, strict=True)]
        self.laplace = sparse.csr_matrix((where[2], (where[0], where[1])), (size, size))
        self.used = np.zeros(size, bool)
        self.used[nodes[:, permittivity > 0].ravel()] = True

        # Cells and nodes of silicon.
        self.nodes = nodes[:, conducts]
        self.wide, self.high = wide[conducts], high[conducts]
        x, y = x[conducts], y[conducts]
        parts = [np.broadcast_to(one(x, y), x.shape) for one in device.doping]
        net = np.sum(parts, axis=0) if parts else np.zeros(len(x))
        self.doping = np.maximum(np.sum(np.abs(parts), axis=0) if parts else np.zeros(len(x)), 1e10)
        quarter = self.wide * self.high / 4
        self.volume = self._share(quarter)
        self.inside = self.volume > 0
        safe = np.where(self.inside, self.volume, 1)
        self.net = self._share(quarter * net)
        doping = np.where(self.inside, self._share(quarter * self.doping) / safe, 1e10)
        self.intrinsic = silicon.intrinsic(doping)
        self.level = np.log(self.intrinsic)
        self.lifetimes = [silicon.lifetime(carrier, doping) for carrier in (0, 1)]
        self.depth = self._depth(nodes, conducts, permittivity, x, y)
        self.surface = self._surface(conducts, permittivity)

        # Charge neutrality, for the contacts and for the first guess.
        net = np.where(self.inside, self.net / safe, 0)
        half = np.sqrt((net / 2) ** 2 + self.intrinsic**2) + np.abs(net) / 2
        many, few = half, self.intrinsic**2 / half
        self.neutral = [np.where(net >= 0, many, few), np.where(net >= 0, few, many)]
        self.rest = self.thermal * np.arcsinh(net / 2 / self.intrinsic)
        self._contacts()
        self._pattern()

    def _share(self, amount: Array) -> Array:
        """Give a quarter of the cells to each corner."""
        return np.bincount(self.nodes.ravel(), np.tile(amount, 4), self.size)

    def _depth(
        self,
        nodes: Index,
        conducts: NDArray[np.bool_],
        permittivity: Array,
        x: Array,
        y: Array,
    ) -> Array:
        """Return the distance from each cell of silicon to the closest insulator, in cm."""
        insulator = np.zeros(self.size, bool)
        insulator[nodes[:, ~conducts & (permittivity > 0)].ravel()] = True
        border = np.flatnonzero(insulator & self.inside)
        distance = np.full(len(x), np.inf)
        down, right = np.divmod(border, len(self.device.x))
        for row in np.unique(down):
            here = right[down == row]
            for part in np.split(here, np.flatnonzero(np.diff(here) > 1) + 1):
                begin, end = self.device.x[part[[0, -1]]]
                aside = np.maximum(0, np.maximum(begin - x, x - end))
                distance = np.minimum(distance, np.hypot(aside, self.device.y[row] - y))
        return np.asarray(distance * 1e-7)

    def _surface(self, conducts: Mask, permittivity: Array) -> Array:
        """Return the length of the border with an insulator that belongs to each node, in cm."""
        rows, columns = self.device.shape
        silicon = conducts.reshape(rows - 1, columns - 1)
        insulator = ~silicon & (permittivity.reshape(silicon.shape) > 0)
        wide, high = (np.diff(grid) * 5e-8 for grid in (self.device.x, self.device.y))
        length = np.zeros((rows, columns))
        flat = (silicon[1:] & insulator[:-1]) | (insulator[1:] & silicon[:-1])
        upright = (silicon[:, 1:] & insulator[:, :-1]) | (insulator[:, 1:] & silicon[:, :-1])
        for side in (slice(None, -1), slice(1, None)):  # half for each end
            length[1:-1, side] += flat * wide
            length[side, 1:-1] += upright * high[:, None]
        return length.ravel()

    def _contacts(self) -> None:
        """Find the nodes of each contact."""
        x, y = (grid.ravel() for grid in np.meshgrid(self.device.x, self.device.y))
        self.contacts: dict[str, Index] = {}
        self.gates: dict[str, float] = {}
        taken = np.zeros(self.size, bool)
        for name, contact in self.device.contacts.items():
            here = self.used.copy()
            for grid, span in ((x, contact.x), (y, contact.y)):
                begin, end = np.broadcast_to(span, 2)
                here &= (grid >= begin - 1e-9) & (grid <= end + 1e-9)
            found = np.flatnonzero(here)
            if not len(found):
                raise ValueError(f"the contact {name} does not touch the device")
            if taken[found].any():
                raise ValueError(f"the contact {name} touches another one")
            taken[found] = True
            if self.inside[found].all():
                if contact.work_function is not None:
                    raise ValueError(f"the contact {name} is on silicon: it has no work function")
            elif contact.work_function is None or self.inside[found].any():
                raise ValueError(f"the contact {name} is on an insulator: it needs a work function")
            else:
                self.gates[name] = contact.work_function - self.device.silicon.middle
            self.contacts[name] = found
        if len(self.gates) == len(self.contacts):
            raise ValueError("a device needs a contact on the silicon")

    def _pattern(self) -> None:
        """Prepare the places of the matrix of the linear system."""
        size = self.size
        fixed = np.concatenate([~self.used, ~self.inside, ~self.inside])
        for name, nodes in self.contacts.items():
            fixed[nodes] = True
            if name not in self.gates:
                fixed[nodes + size] = fixed[nodes + 2 * size] = True
        # The order of the unknowns: with this one the elimination is about three times faster.
        order = np.array(_dissect(0, self.device.shape[1], 0, self.device.shape[0]))
        unknown = (order[:, None] + size * np.arange(3)).ravel()
        self.free = unknown[~fixed[unknown]]
        number = np.full(3 * size, -1)
        number[self.free] = np.arange(len(self.free))
        laplace = self.laplace.tocoo()
        every = np.arange(size)
        rows = [laplace.row, every, every]
        columns = [laplace.col, every + size, every + 2 * size]
        for carrier in (1, 2):  # recombination
            rows += [every + carrier * size] * 2
            columns += [every + size, every + 2 * size]
            cells = self.nodes + carrier * size
            both = np.concatenate([self.nodes, cells])
            rows.append(np.repeat(cells[:, None], 8, axis=1).ravel())
            columns.append(np.repeat(both[None], 4, axis=0).ravel())
        row, column = number[np.concatenate(rows)], number[np.concatenate(columns)]
        self.kept = np.flatnonzero((row >= 0) & (column >= 0))
        count = len(self.free)
        key = column[self.kept].astype(np.int64) * count + row[self.kept]
        unique, self.target = np.unique(key, return_inverse=True)
        self.row = (unique % count).astype(np.int32)
        self.column = (unique // count).astype(np.int32)
        self.start = np.searchsorted(self.column, np.arange(count + 1)).astype(np.int32)

        # The equations at the nodes of a contact give its current, and their potential is known.
        owner, known = np.full(3 * size, -1), np.full(3 * size, -1)
        for place, (name, nodes) in enumerate(self.contacts.items()):
            owner[nodes] = known[nodes] = place
            if name not in self.gates:
                owner[nodes + size] = owner[nodes + 2 * size] = place
        every_row, every_column = np.concatenate(rows), np.concatenate(columns)
        side = len(self.contacts)
        self.borders = []
        for down, right, wide in (
            (number, known, side),
            (owner, number, count),
            (owner, known, side),
        ):
            one, two = down[every_row], right[every_column]
            here = np.flatnonzero((one >= 0) & (two >= 0))
            self.borders.append((here, one[here] * wide + two[here], every_row[here] // size))

    def flux(
        self, carrier: int, potential: Array, density: Array, frozen: bool, least: float
    ) -> tuple[Array, Array]:
        """Return the carriers that arrive to each corner of the cells, and the derivatives."""
        count = self.nodes.shape[1]
        corners = []
        for kind, values in enumerate((potential, density)):
            for corner in range(4):
                slope = np.zeros((8, count))
                slope[4 * kind + corner] = 1
                corners.append(Dual(values[self.nodes[corner]], slope))
        volts, amount = corners[:4], corners[4:]
        mobility = self._mobility(carrier, volts, amount, frozen, least)
        value, slope = np.zeros((4, count)), np.zeros((4, 8, count))
        for (i, j), (back, there) in zip(SIDES, self._jumps(carrier, volts, amount), strict=True):
            moved = (there - back) * mobility
            value[i] += moved.value
            value[j] -= moved.value
            slope[i] += moved.slope
            slope[j] -= moved.slope
        return value, slope

    def _jumps(
        self, carrier: int, volts: list[Dual], amount: list[Dual]
    ) -> Iterator[tuple[Dual, Dual]]:
        """Return the carriers that leave the first corner of each side, and the ones that arrive.

        They are for a mobility of one. The formula is the one of Scharfetter and Gummel.
        """
        sign = 1 if carrier == 0 else -1
        level = [self.level[nodes] for nodes in self.nodes]
        sizes = ((self.wide, self.high),) * 2 + ((self.high, self.wide),) * 2
        for (i, j), (long, wide) in zip(SIDES, sizes, strict=True):
            step = (volts[j] - volts[i]) * (sign / self.thermal) + (level[j] - level[i])
            size = self.thermal * wide / 2 / long
            yield amount[i] * bernoulli(-step) * size, amount[j] * bernoulli(step) * size

    def _mobility(
        self, carrier: int, volts: list[Dual], amount: list[Dual], frozen: bool, least: float
    ) -> Any:
        """Return the mobility in each cell."""
        level = [self.level[nodes] for nodes in self.nodes]
        sign = 1 if carrier == 0 else -1

        def gradient(value: list[Any]) -> tuple[Any, Any]:
            aside = (value[1] - value[0] + value[3] - value[2]) / (2 * self.wide)
            down = (value[2] - value[0] + value[3] - value[1]) / (2 * self.high)
            return aside, down

        # Without derivatives the mobility is only a number for each cell.
        plain = [one.value for one in volts] if frozen else volts
        filled: list[Any] = []
        for one, corner in zip(amount, self.nodes, strict=True):
            floor = least * self.intrinsic[corner]
            filled.append(log(one.apply(np.maximum(one.value, floor), one.value > floor)))
        if frozen:
            filled = [one.value for one in filled]
        fermi = [
            v - sign * self.thermal * (f - z) for v, f, z in zip(plain, filled, level, strict=True)
        ]
        aside, down = gradient(fermi)
        across = (gradient(plain)[1] ** 2 + 1.0) ** 0.5
        return self.device.silicon.mobility(
            carrier,
            (aside**2 + down**2 + 1.0) ** 0.5,
            across,
            self.doping,
            self.depth,
            self.device.silicon.temperature,
        )

    def moves(self, carrier: int, inside: Inside) -> tuple[Array, Array, Array]:
        """Return how many carriers cross each side of the cells in both directions.

        They are the ones that leave the first corner and the ones that arrive to it, in each
        second and cm of width. The last result is the mobility of the cells.
        """
        none = np.zeros((0, self.nodes.shape[1]))
        density = inside.holes if carrier else inside.electrons
        volts, amount = (
            [Dual(values[nodes], none) for nodes in self.nodes]
            for values in (inside.potential, density)
        )
        mobility = np.asarray(self._mobility(carrier, volts, amount, True, Past().least))
        pairs = [(back.value, there.value) for back, there in self._jumps(carrier, volts, amount)]
        back, there = np.swapaxes(pairs, 0, 1) * mobility
        return back, there, mobility

    def equations(
        self, inside: Inside, frozen: bool, past: Past
    ) -> tuple[NDArray[Any], NDArray[Any], Array]:
        """Return what is left of each equation, and the derivatives in the order of the pattern.

        The last result is the current of the carriers through the contacts.
        """
        electrons, holes = inside.electrons, inside.holes
        size = self.size
        poisson = self.laplace @ inside.potential + (holes - electrons) * self.volume + self.net
        left = [poisson]
        slopes = [self.laplace.tocoo().data, -self.volume, self.volume]
        # Recombination in the defects (Shockley, Read and Hall).
        time_n, time_p = self.lifetimes
        extra = electrons * holes - self.intrinsic**2
        slow = time_p * (electrons + self.intrinsic) + time_n * (holes + self.intrinsic)
        lost = extra / slow * self.volume
        by_n = (holes - extra / slow * time_p) / slow * self.volume
        by_p = (electrons - extra / slow * time_n) / slow * self.volume
        current = np.zeros(len(self.contacts))
        for carrier, (density, old) in enumerate(
            ((electrons, past.electrons), (holes, past.holes))
        ):
            value, slope = self.flux(carrier, inside.potential, density, frozen, past.least)
            arrived = np.bincount(self.nodes.ravel(), value.ravel(), size)
            # The electrons that arrive to a contact are a current that enters through it.
            current += (1 - 2 * carrier) * self.join(arrived)
            left.append(arrived - lost - (past.rate * density + old) * self.volume)
            stored = past.rate * self.volume
            slopes += [-by_n - stored, -by_p] if carrier == 0 else [-by_n, -by_p - stored]
            slopes.append(slope.ravel())
        return np.concatenate(left), np.concatenate(slopes), current * AMPERES

    def floor(self, past: Past) -> Array | float:
        """Return the density below which an error does not matter: only with time."""
        if not past.rate:
            return 0.0
        return np.asarray(self.intrinsic + 1e-5 * (self.neutral[0] + self.neutral[1]))

    def join(self, amount: Array) -> Array:
        """Add the carriers at the nodes of each contact on silicon."""
        return np.array(
            [
                0.0 if name in self.gates else amount[nodes].sum()
                for name, nodes in self.contacts.items()
            ]
        )

    def charge(self, inside: Inside) -> Array:
        """Return the charge on the metal of each contact, in C for each um."""
        left = self.laplace @ inside.potential + (inside.holes - inside.electrons) * self.volume
        left += self.net
        total = np.array([-left[nodes].sum() for nodes in self.contacts.values()])
        return np.asarray(total * AMPERES)

    def current(self, inside: Inside, past: Past) -> Array:
        """Return the current that enters through each contact, in A for each um."""
        total = np.zeros(len(self.contacts))
        for sign, carrier, density in ((1, 0, inside.electrons), (-1, 1, inside.holes)):
            value, _ = self.flux(carrier, inside.potential, density, True, past.least)
            total += sign * self.join(np.bincount(self.nodes.ravel(), value.ravel(), self.size))
        moved = past.rate * self.charge(inside) + past.charge
        return np.asarray(total * AMPERES + moved)

    def linear(self, inside: Inside, frozen: bool, past: Past, moves: Mask) -> Linear:
        """Solve the equations around a point. ``moves`` are the contacts that can change."""
        left, slopes, current = self.equations(inside, frozen, past)
        _, factors, scale, largest = self._factors(slopes, inside, past)
        count, side = len(self.free), len(self.contacts)
        change = scale * factors.solve(-left[self.free] / largest)
        current = current + past.rate * self.charge(inside) + past.charge
        none = np.zeros((side, side), slopes.dtype)
        if not moves.any():
            return Linear(change, np.zeros((count, side)), current, none)

        # The current through a contact: the charge of its metal, the electrons and the holes.
        weight = AMPERES * np.array([-past.rate, 1, -1])
        known, inner, outer = (
            _gather(place, slopes[here] * (1 if part == 0 else weight[kind]), side * wide)
            for part, ((here, place, kind), wide) in enumerate(
                zip(self.borders, (count, count, side), strict=True)
            )
        )
        known = known.reshape(count, side)[:, moves]
        inner = inner.reshape(side, count)
        response = np.zeros((count, side), slopes.dtype)
        response[:, moves] = factors.solve(np.asfortranarray(-known / largest[:, None]))
        response *= scale[:, None]
        conductance = outer.reshape(side, side) + inner @ response
        conductance[:, ~moves] = 0
        return Linear(change, response, current + inner @ change, conductance)

    def _factors(
        self, slopes: NDArray[Any], inside: Inside, past: Past
    ) -> tuple[Any, Any, Array, Array]:
        """Return the matrix, its factors, and the scale of its columns and of its rows."""
        if not np.isfinite(slopes).all():
            raise FloatingPointError("the equations have no value at this point")
        count = len(self.free)
        thermal = np.full(self.size, self.thermal)
        floor = self.floor(past)
        densities = [np.abs(one) + floor for one in (inside.electrons, inside.holes)]
        scale = np.concatenate([thermal, *densities])[self.free]
        data = _gather(self.target, slopes[self.kept], len(self.row)) * scale[self.column]
        largest = np.zeros(count)
        np.maximum.at(largest, self.row, np.abs(data))
        matrix = sparse.csc_matrix((data / largest[self.row], self.row, self.start), (count, count))
        factors = splu(
            matrix, permc_spec="NATURAL", diag_pivot_thresh=0.01, options={"SymmetricMode": True}
        )
        return matrix, factors, scale, largest

    def pull(self, inside: Inside, contact: str) -> Array:
        """Return how much one more unit in each equation changes the current of a contact.

        The rows are the equations of the potential, the electrons and the holes. One transposed
        system gives all the places at the same time.
        """
        _, slopes, _ = self.equations(inside, False, Past())
        matrix, factors, scale, largest = self._factors(slopes, inside, Past())
        count, place = len(self.free), list(self.contacts).index(contact)
        here, target, kind = self.borders[1]
        inner = _gather(
            target,
            slopes[here] * (AMPERES * np.array([0, 1, -1]))[kind],
            len(self.contacts) * count,
        ).reshape(-1, count)[place]
        result = np.zeros((3, self.size))
        goal = -inner * scale
        found = factors.solve(goal, trans="T")
        found += factors.solve(goal - matrix.T @ found, trans="T")
        result.ravel()[self.free] = found / largest
        # What arrives to the contact is already a current.
        result[1:, self.contacts[contact]] = [[AMPERES], [-AMPERES]]
        return result

    def boundary(self, volts: Array, inside: Inside) -> None:
        """Write the values at the contacts."""
        for volt, (name, nodes) in zip(volts, self.contacts.items(), strict=True):
            if name in self.gates:
                inside.potential[nodes] = volt - self.gates[name]
            else:
                inside.potential[nodes] = self.rest[nodes] + volt
                inside.electrons[nodes] = self.neutral[0][nodes]
                inside.holes[nodes] = self.neutral[1][nodes]

    def equilibrium(self, volts: Array) -> Inside:
        """Solve only the potential: without voltages in the silicon there is no current."""
        inside = Inside(self.rest.copy(), self.neutral[0].copy(), self.neutral[1].copy())
        self.boundary(volts, inside)
        potential = inside.potential
        free = self.used.copy()
        for nodes in self.contacts.values():
            free[nodes] = False
        matrix = self.laplace[free][:, free]
        for _ in range(300):
            reduced = np.clip(potential / self.thermal, -200, 200)
            electrons = np.where(self.inside, self.intrinsic * np.exp(reduced), 0)
            holes = np.where(self.inside, self.intrinsic * np.exp(-reduced), 0)
            left = self.laplace @ potential + (holes - electrons) * self.volume + self.net
            slope = sparse.diags((electrons + holes)[free] * self.volume[free] / self.thermal)
            change = splu((matrix - slope).tocsc()).solve(-left[free])
            size = np.abs(change)
            # A large step follows the logarithm of the exponential growth of the charge.
            potential[free] += np.sign(change) * np.minimum(
                size, self.thermal * (1 + np.log1p(size / self.thermal))
            )
            if size.max(initial=0) < 1e-11:
                break
        else:
            raise ConvergenceError("the potential without current does not converge")
        reduced = np.where(self.inside, potential / self.thermal, 0)
        inside = Inside(potential, *(np.exp(sign * reduced) * self.intrinsic for sign in (1, -1)))
        inside.electrons[~self.inside] = inside.holes[~self.inside] = 1
        self.boundary(volts, inside)
        return inside
