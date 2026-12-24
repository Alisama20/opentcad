"""Solve the electric potential, the electrons and the holes of a device."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse
from scipy.sparse.linalg import splu

from ._dual import Dual, bernoulli, log
from .device import Device
from .physics import CHARGE, VACUUM

Array = NDArray[np.float64]
# Corners of a cell that each side joins: two horizontal and two vertical sides.
SIDES = ((0, 1), (2, 3), (0, 2), (1, 3))


class ConvergenceError(RuntimeError):
    """The solver did not find a solution, even with small steps of the voltages."""


@dataclass(frozen=True, eq=False)
class State:
    """Solution for some voltages. The maps have the shape of ``device.shape``.

    ``potential`` is in V, with zero in silicon without doping and without voltage. ``electrons``
    and ``holes`` are in 1/cm3, and they are zero in an insulator. ``current`` is what enters
    through each contact, in A for each um of width.
    """

    device: Device
    voltage: dict[str, float]
    current: dict[str, float]
    potential: Array
    electrons: Array
    holes: Array

    @property
    def field(self) -> tuple[Array, Array]:
        """Electric field in both directions in the cells of the grid, in V/cm."""
        sideways = -np.diff(self.potential, axis=1) / np.diff(self.device.x) * 1e7
        down = -np.diff(self.potential, axis=0) / np.diff(self.device.y)[:, None] * 1e7
        return (sideways[1:] + sideways[:-1]) / 2, (down[:, 1:] + down[:, :-1]) / 2


@dataclass(frozen=True, eq=False)
class Curve:
    """Currents and voltages of each contact in a sweep, and the state at the end."""

    voltage: dict[str, Array]
    current: dict[str, Array]
    last: State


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


class _System:
    """The equations of a device on its grid."""

    def __init__(self, device: Device) -> None:
        """Compute what does not depend on the voltages."""
        self.device = device
        self.before: State | None = None  # the state before the last one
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
        nodes: NDArray[np.int_],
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

    def _contacts(self) -> None:
        """Find the nodes of each contact."""
        x, y = (grid.ravel() for grid in np.meshgrid(self.device.x, self.device.y))
        self.contacts: dict[str, NDArray[np.int_]] = {}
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

    def flux(
        self, carrier: int, potential: Array, density: Array, frozen: bool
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
        level = [self.level[self.nodes[corner]] for corner in range(4)]
        sign = 1 if carrier == 0 else -1

        def gradient(value: list[Any]) -> tuple[Any, Any]:
            aside = (value[1] - value[0] + value[3] - value[2]) / (2 * self.wide)
            down = (value[2] - value[0] + value[3] - value[1]) / (2 * self.high)
            return aside, down

        # Without derivatives the mobility is only a number for each cell.
        plain = [one.value for one in volts] if frozen else volts
        filled = [np.log(one.value) if frozen else log(one) for one in amount]
        fermi = [
            v - sign * self.thermal * (f - z) for v, f, z in zip(plain, filled, level, strict=True)
        ]
        aside, down = gradient(fermi)
        across = (gradient(plain)[1] ** 2 + 1.0) ** 0.5
        mobility = self.device.silicon.mobility(
            carrier,
            (aside**2 + down**2 + 1.0) ** 0.5,
            across,
            self.doping,
            self.depth,
            self.device.silicon.temperature,
        )
        value, slope = np.zeros((4, count)), np.zeros((4, 8, count))
        sizes = (
            (self.wide, self.high),
            (self.wide, self.high),
            (self.high, self.wide),
            (self.high, self.wide),
        )
        for (i, j), (long, wide) in zip(SIDES, sizes, strict=True):
            step = (volts[j] - volts[i]) * (sign / self.thermal) + (level[j] - level[i])
            moved = amount[j] * bernoulli(step) - amount[i] * bernoulli(-step)
            moved = moved * (self.thermal * wide / 2 / long) * mobility
            value[i] += moved.value
            value[j] -= moved.value
            slope[i] += moved.slope
            slope[j] -= moved.slope
        return value, slope

    def equations(
        self, potential: Array, density: list[Array], frozen: bool
    ) -> tuple[Array, Array]:
        """Return what is left of each equation, and the derivatives in the order of the pattern."""
        electrons, holes = density
        size = self.size
        left = np.empty(3 * size)
        left[:size] = self.laplace @ potential + (holes - electrons) * self.volume + self.net
        slopes = [self.laplace.tocoo().data, -self.volume, self.volume]
        # Recombination in the defects (Shockley, Read and Hall).
        time_n, time_p = self.lifetimes
        extra = electrons * holes - self.intrinsic**2
        slow = time_p * (electrons + self.intrinsic) + time_n * (holes + self.intrinsic)
        lost = extra / slow * self.volume
        by_n = (holes - extra / slow * time_p) / slow * self.volume
        by_p = (electrons - extra / slow * time_n) / slow * self.volume
        for carrier in (0, 1):
            value, slope = self.flux(carrier, potential, density[carrier], frozen)
            begin = (carrier + 1) * size
            arrived = np.bincount(self.nodes.ravel(), value.ravel(), size)
            left[begin : begin + size] = arrived - lost
            slopes += [-by_n, -by_p, slope.ravel()]
        return left, np.concatenate(slopes)

    def boundary(
        self, voltage: Mapping[str, float], potential: Array, density: list[Array]
    ) -> None:
        """Write the values at the contacts."""
        for name, nodes in self.contacts.items():
            if name in self.gates:
                potential[nodes] = voltage[name] - self.gates[name]
            else:
                potential[nodes] = self.rest[nodes] + voltage[name]
                for carrier in (0, 1):
                    density[carrier][nodes] = self.neutral[carrier][nodes]

    def equilibrium(self, voltage: Mapping[str, float]) -> State:
        """Solve only the potential: without voltages in the silicon there is no current."""
        potential, density = self.rest.copy(), [one.copy() for one in self.neutral]
        self.boundary(voltage, potential, density)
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
        reduced = potential / self.thermal
        density = [np.where(self.inside, self.intrinsic * np.exp(s * reduced), 1) for s in (1, -1)]
        self.boundary(voltage, potential, density)
        return self.state(voltage, potential, density)

    def newton(self, voltage: Mapping[str, float], guess: State) -> State | None:
        """Solve all the equations from a close state, or return None if it does not converge."""
        size, free = self.size, self.free
        potential = np.nan_to_num(guess.potential.ravel())
        density = [
            np.where(self.inside, one.ravel(), 1).astype(float)
            for one in (guess.electrons, guess.holes)
        ]
        self.boundary(voltage, potential, density)
        frozen = True  # the mobility stays constant in the first steps
        for _ in range(30):
            left, slopes = self.equations(potential, density, frozen)
            if not np.isfinite(slopes).all():
                return None
            scale = np.concatenate([np.full(size, self.thermal), *density])[free]
            data = np.bincount(self.target, slopes[self.kept], len(self.row)) * scale[self.column]
            largest = np.zeros(len(free))
            np.maximum.at(largest, self.row, np.abs(data))
            matrix = sparse.csc_matrix(
                (data / largest[self.row], self.row, self.start), (len(free), len(free))
            )
            try:
                factors = splu(
                    matrix,
                    permc_spec="NATURAL",
                    diag_pivot_thresh=0.01,
                    options={"SymmetricMode": True},
                )
                change = factors.solve(-left[free] / largest)
            except RuntimeError:  # the matrix is singular
                return None
            full = np.zeros(3 * size)
            full[free] = change
            volts = float(np.abs(full[:size]).max() * self.thermal)
            if not np.isfinite(volts) or volts > 100:
                return None
            damp = min(1.0, 0.5 / volts) if volts > 0 else 1.0
            potential += damp * self.thermal * full[:size]
            for carrier in (0, 1):
                part = damp * full[(carrier + 1) * size : (carrier + 2) * size]
                density[carrier] = density[carrier] * np.maximum(1 + part, 0.01)
            relative = float(np.abs(full[size:]).max())
            if not frozen and volts < 1e-7 and relative < 1e-4:
                return self.state(voltage, potential, density)
            frozen = frozen and not (volts < 2e-3 and relative < 0.3)
        return None

    def state(self, voltage: Mapping[str, float], potential: Array, density: list[Array]) -> State:
        """Compute the currents, and give their shape to the maps."""
        flows = []
        for carrier in (0, 1):
            value, _ = self.flux(carrier, potential, density[carrier], frozen=True)
            flows.append(np.bincount(self.nodes.ravel(), value.ravel(), self.size))
        current = {}
        for name, nodes in self.contacts.items():
            # The electrons that arrive to a contact are a current that enters through it.
            total = 0.0 if name in self.gates else (flows[0][nodes] - flows[1][nodes]).sum()
            current[name] = float(CHARGE * 1e-4 * total)
        shape = self.device.shape
        return State(
            self.device,
            {name: float(voltage[name]) for name in self.contacts},
            current,
            np.where(self.used, potential, np.nan).reshape(shape),
            *(np.where(self.inside, one, 0).reshape(shape) for one in density),
        )

    def guess(self, state: State, voltage: Mapping[str, float]) -> State:
        """Continue the change of the last two states until these voltages, if they are in line."""
        before = self.before
        if before is None:
            return state
        last = np.array([state.voltage[name] - before.voltage[name] for name in voltage])
        new = np.array([voltage[name] - state.voltage[name] for name in voltage])
        ratio = float(last @ new / max(last @ last, 1e-20))
        if not 0 < ratio <= 2 or np.abs(new - ratio * last).max() > 1e-9:
            return state
        carriers = []
        for one, old in ((state.electrons, before.electrons), (state.holes, before.holes)):
            growth = np.log(np.where(one > 0, one, 1) / np.where(old > 0, old, 1))
            carriers.append(one * np.exp(np.clip(ratio * growth, -5, 5)))
        potential = state.potential + ratio * (state.potential - before.potential)
        return State(self.device, state.voltage, state.current, potential, *carriers)

    def move(self, state: State, voltage: Mapping[str, float], step: float) -> State:
        """Go from a state to other voltages in small steps."""
        begin = state.voltage
        distance = max(abs(voltage[name] - begin[name]) for name in begin)
        done, part = 0.0, min(1.0, step / distance) if distance > 0 else 1.0
        while done < 1:
            goal = min(1.0, done + part)
            between = {name: begin[name] + goal * (voltage[name] - begin[name]) for name in begin}
            guess = self.guess(state, between)
            found = self.newton(between, guess)
            if found is None and guess is not state:
                found = self.newton(between, state)
            if found is None:
                part /= 2
                if part * distance < 1e-4:
                    raise ConvergenceError(f"no solution near {between}")
            else:
                self.before, state = state, found
                done, part = goal, part * 1.5
        return state


def _voltages(system: _System, given: Mapping[str, Any]) -> dict[str, Any]:
    """Check the names of the contacts, and write zero for the others."""
    for name in given:
        if name not in system.contacts:
            raise ValueError(
                f"the device has no contact {name}: it has {', '.join(system.contacts)}"
            )
    return {name: given.get(name, 0.0) for name in system.contacts}


def solve(device: Device, *, step: float = 0.2, **voltage: float) -> State:
    """Find the state of a device with these voltages at its contacts. The others are at zero.

    ``step`` is the largest change of a voltage in the way from the equilibrium, in V.
    """
    curve = sweep(device, step=step, **voltage)
    return curve.last


def sweep(device: Device, *, step: float = 0.2, **voltage: ArrayLike) -> Curve:
    """Find the currents of a device for a list of voltages at one or more of its contacts.

    >>> from opentcad import mosfet
    >>> curve = sweep(mosfet(mesh=2), gate=[0, 1], drain=0.05)
    >>> curve.current["drain"].shape
    (2,)
    """
    system = _System(device)
    every = _voltages(system, voltage)
    table = dict(
        zip(every, np.broadcast_arrays(*(np.atleast_1d(v) for v in every.values())), strict=True)
    )
    if next(iter(table.values())).ndim != 1 or not len(next(iter(table.values()))):
        raise ValueError("the voltages are numbers or lists")
    if not all(np.isfinite(values).all() for values in table.values()):
        raise ValueError("the voltages have to be finite")
    first = {name: float(values[0]) for name, values in table.items()}
    state = system.equilibrium(
        {name: v if name in system.gates else 0.0 for name, v in first.items()}
    )
    currents: dict[str, list[float]] = {name: [] for name in system.contacts}
    for k in range(len(next(iter(table.values())))):
        state = system.move(state, {name: float(values[k]) for name, values in table.items()}, step)
        for name, value in state.current.items():
            currents[name].append(value)
    return Curve(
        {name: np.array(values, dtype=float) for name, values in table.items()},
        {name: np.array(values) for name, values in currents.items()},
        state,
    )
