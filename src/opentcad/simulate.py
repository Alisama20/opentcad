"""Solve devices and circuits: constant voltages, voltages that change in time, small signals."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._network import Memory, Network, Point
from ._system import TINY, Array, ConvergenceError, Inside, Past, System
from .circuit import GROUND, Circuit
from .device import Device

Wave = float | tuple[ArrayLike, ArrayLike] | Callable[[float], float]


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
    """Voltages and currents in a sweep, and the states of the devices at the end.

    For a device the names are the ones of its contacts, and the currents are in A for each um of
    width. For a circuit they are the ones of its nodes, and ``current`` has what the voltages from
    outside give to the circuit, in A.
    """

    voltage: dict[str, Array]
    current: dict[str, Array]
    states: tuple[State, ...]

    @property
    def last(self) -> State:
        """The state of the device at the end: the first one, in a circuit."""
        return self.states[0]


@dataclass(frozen=True, eq=False)
class Signal(Curve):
    """Voltages and currents for each ``time``, in s."""

    time: Array


@dataclass(frozen=True, eq=False)
class Admittance:
    """Response of the currents of a device to a small and fast change of its voltages.

    ``matrix`` has the current of each contact (rows) for one volt at each one (columns), in S for
    each um of width. The order is the one of ``contacts``.
    """

    contacts: tuple[str, ...]
    frequency: float
    matrix: NDArray[np.complex128]

    def conductance(self, current: str, voltage: str) -> float:
        """Return the current in phase with the voltage, in S for each um."""
        return float(self._entry(current, voltage).real)

    def capacitance(self, current: str, voltage: str) -> float:
        """Return the charge of a contact for one volt at another one, in F for each um.

        It is positive for a contact with itself, and usually negative for two different ones.
        """
        return float(self._entry(current, voltage).imag / (2 * np.pi * self.frequency))

    def _entry(self, current: str, voltage: str) -> complex:
        for name in (current, voltage):
            if name not in self.contacts:
                raise ValueError(f"the device has no contact {name}")
        return complex(self.matrix[self.contacts.index(current), self.contacts.index(voltage)])


def _state(system: System, names: list[str], volts: Array, inside: Inside, past: Past) -> State:
    """Give their shape to the maps of a device."""
    shape = system.device.shape
    return State(
        system.device,
        dict(zip(names, volts.tolist(), strict=True)),
        dict(zip(names, system.current(inside, past).tolist(), strict=True)),
        np.where(system.used, inside.potential, np.nan).reshape(shape),
        np.where(system.inside, np.maximum(inside.electrons, 0), 0).reshape(shape),
        np.where(system.inside, np.maximum(inside.holes, 0), 0).reshape(shape),
    )


def again(state: State) -> tuple[System, Inside]:
    """Return the equations of a device, and its solution as they use it."""
    system = System(state.device)
    densities = (
        np.where(system.inside, np.maximum(one.ravel(), TINY), 1.0)
        for one in (state.electrons, state.holes)
    )
    return system, Inside(np.nan_to_num(state.potential.ravel()), *densities)


class _Record:
    """The voltages and the currents of each point."""

    def __init__(self, network: Network, free: NDArray[np.bool_]) -> None:
        self.network, self.free = network, free
        self.volts: list[Array] = []
        self.amperes: list[Array] = []

    def add(self, point: Point, memory: Memory) -> None:
        """Keep a point."""
        self.volts.append(point.volts)
        self.amperes.append(self.network.currents(point, memory))

    def tables(self, point: Point, memory: Memory) -> tuple[Any, Any, Any]:
        """Return the voltages, the currents and the last states."""
        network = self.network
        names = network.names
        volts, amperes = np.array(self.volts).T, np.array(self.amperes).T
        return (
            dict(zip(names, volts, strict=True)),
            {n: one for n, one, free in zip(names, amperes, self.free, strict=True) if not free},
            tuple(
                _state(system, list(system.contacts), point.volts[places], inside, past)
                for system, places, inside, past in zip(
                    network.systems, network.places, point.insides, memory.insides, strict=True
                )
            ),
        )


def _names(network: Network, given: Mapping[str, Any]) -> tuple[dict[str, Any], NDArray[np.bool_]]:
    """Check the names, and say which nodes find their voltage: none in a device."""
    circuit = isinstance(network.target, Circuit)
    for name in given:
        if name not in network.names or (circuit and name == GROUND):
            kind = ("circuit", "node") if circuit else ("device", "contact")
            raise ValueError(
                f"the {kind[0]} has no {kind[1]} {name}: it has {', '.join(network.names)}"
            )
    free = [circuit and name not in given and name != GROUND for name in network.names]
    return {name: given.get(name, 0.0) for name in network.names}, np.array(free)


def solve(target: Device | Circuit, *, step: float = 0.2, **voltage: float) -> State:
    """Find the state of a device with these voltages at its contacts. The others are at zero.

    ``step`` is the largest change of a voltage in the way from the equilibrium, in V.
    """
    return sweep(target, step=step, **voltage).last


def sweep(target: Device | Circuit, *, step: float = 0.2, **voltage: ArrayLike) -> Curve:
    """Find the currents of a device for a list of voltages at one or more of its contacts.

    In a circuit the names are the ones of the nodes. A node without a voltage finds its own.

    >>> from opentcad import mosfet
    >>> curve = sweep(mosfet(mesh=2), gate=[0, 1], drain=0.05)
    >>> curve.current["drain"].shape
    (2,)
    """
    network = Network(target)
    every, free = _names(network, voltage)
    table = np.array(np.broadcast_arrays(*(np.atleast_1d(v) for v in every.values())), dtype=float)
    if table.ndim != 2 or not table.shape[1]:
        raise ValueError("the voltages are numbers or lists")
    if not np.isfinite(table).all():
        raise ValueError("the voltages have to be finite")
    network.paths(free)
    points = [network.equilibrium(table[:, 0])]
    record = _Record(network, free)
    for volts in table.T:
        points = network.move(points, volts, free, step)
        record.add(points[0], network.still)
    return Curve(*record.tables(points[0], network.still))


def small_signal(state: State, frequency: float) -> Admittance:
    """Find how the currents of a device follow a small wave at each contact, in Hz.

    >>> from opentcad import mosfet
    >>> state = solve(mosfet(mesh=2), gate=1, drain=1)
    >>> small = small_signal(state, 1e6)
    >>> bool(small.capacitance("gate", "gate") > 0)
    True
    """
    if not frequency > 0:
        raise ValueError("the frequency has to be positive")
    system, inside = again(state)
    every = np.ones(len(system.contacts), bool)
    linear = system.linear(inside, False, Past(rate=2j * np.pi * frequency), every)
    return Admittance(tuple(system.contacts), float(frequency), linear.conductance)


def _wave(name: str, wave: Any, until: float) -> tuple[Callable[[float], float], list[float]]:
    """Return a voltage as a function of the time, and the times at which its slope changes."""
    if callable(wave):
        return wave, []
    if isinstance(wave, int | float | np.number) and np.isfinite(wave):
        return (lambda _: float(wave)), []
    try:
        times, volts = (np.asarray(one, dtype=float) for one in wave)
        good = times.shape == volts.shape and times.ndim == 1 and len(times) > 0
        good = good and bool(np.isfinite(times + volts).all() and np.all(np.diff(times) > 0))
    except (TypeError, ValueError):
        good = False
    if not good:
        raise ValueError(
            f"the voltage {name} is a number, a function of the time, or a pair of lists with "
            "times that grow and voltages"
        )
    return (
        lambda time: float(np.interp(time, times, volts)),
        [float(time) for time in times if 0 < time < until],
    )


def transient(
    target: Device | Circuit,
    until: float,
    *,
    tolerance: float = 1e-3,
    largest: float | None = None,
    start: Mapping[str, float] | None = None,
    **voltage: Wave,
) -> Signal:
    """Follow a device or a circuit in time, from a constant state at zero to ``until``, in s.

    Each voltage is a number, a pair of lists with times and voltages that are joined with lines,
    or a function of the time. The steps change to keep the error of each one below ``tolerance``,
    in V. ``largest`` is the longest step. ``start`` has the voltages of some nodes of a circuit
    before the time zero: then they are free.

    >>> from opentcad import mosfet
    >>> device = mosfet(mesh=2)
    >>> signal = transient(device, 3e-11, gate=([0, 1e-11], [0, 1]), drain=1)
    >>> bool(signal.current["gate"][3] > 0)
    True
    """
    if not (until > 0 and tolerance > 0 and (largest is None or largest > 0)):
        raise ValueError("the time, the tolerance and the largest step have to be positive")
    largest = largest or until / 20
    network = Network(target)
    every, free = _names(network, voltage)
    waves, stops = [], {until}
    for name, wave in every.items():
        function, corners = _wave(name, wave, until)
        waves.append(function)
        stops.update(corners)

    def known(time: float) -> Array:
        return np.array([wave(time) for wave in waves], dtype=float)

    volts, before = known(0.0), free.copy()
    for name, value in (start or {}).items():
        if name not in network.names or not free[network.names.index(name)]:
            raise ValueError(f"start has a voltage for {name}, and it is not a free node")
        volts[network.names.index(name)] = value
        before[network.names.index(name)] = False
    network.paths(before)
    point = network.move([network.equilibrium(volts)], volts, before, 0.2)[0]
    record = _Record(network, free)
    record.add(point, network.still)
    times = [0.0]
    memory = network.still
    # The last three points without a corner between them, and the charge of the contacts.
    history = [(0.0, point, network.charges(point))]
    ends = sorted(stops)
    first = 1e-3
    size = first * ends[0]
    while ends:
        time = times[-1]
        left = ends[0] - time
        size = min(size, largest)
        # Without a last step that is too small.
        size = left if size > 0.999 * left else min(size, left / 2) if size > left / 2 else size
        new = ends[0] if size == left else time + size
        ages = [new - one[0] for one in history]
        memory = network.memory(history, size)
        weights = [
            float(np.prod([b / (b - a) for j, b in enumerate(ages) if j != i]))
            for i, a in enumerate(ages)
        ]
        guess = network.extend([one[1] for one in history], weights)
        found = network.newton(known(new), free, guess, memory, frozen=False)
        if found is None:
            found = network.newton(known(new), free, history[0][1], memory)
        error = 0.0
        if found is not None and len(history) > 1:
            # The error of the formula, from the distance to the guess (Milne).
            part = ages[0] / ages[1]
            if len(history) == 3:
                part = ages[0] * ages[1] / (ages[0] + ages[1]) / ages[2]
            error = part * network.distance(found, guess)
        if found is None or error > 2 * tolerance:
            size *= 0.25 if found is None else max(0.2, 0.8 * (tolerance / error) ** (1 / 3))
            if size < 1e-9 * until:
                raise ConvergenceError(f"no solution near the time {time:.3g} s")
            continue
        times.append(new)
        record.add(found, memory)
        history = [(new, found, network.charges(found)), *history[:2]]
        size *= float(np.clip(0.8 * (tolerance / max(error, 1e-12)) ** (1 / 3), 0.3, 2))
        if new == ends[0]:
            ends.pop(0)
            history = history[:1]  # the slopes change here
            if ends:
                size = first * (ends[0] - new)
    return Signal(*record.tables(history[0][1], memory), np.array(times))
