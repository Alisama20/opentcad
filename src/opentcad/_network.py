"""The equations of one or more devices joined by wires."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from ._system import TINY, Array, ConvergenceError, Inside, Linear, Mask, Past, System
from .circuit import Circuit
from .device import Device


@dataclass(frozen=True, eq=False)
class Point:
    """The voltage of each node, and the inside of each device."""

    volts: Array
    insides: list[Inside]


@dataclass(frozen=True, eq=False)
class Memory:
    """What the equations need from the past: one for each device, and one for the wires."""

    rate: float
    insides: list[Past]
    wires: Array


class Network:
    """The devices, the resistors and the capacitors between some nodes."""

    def __init__(self, target: Device | Circuit) -> None:
        """Compute what does not depend on the voltages."""
        self.target = target
        if isinstance(target, Device):
            self.names = list(target.contacts)
            self.systems = [System(target)]
            self.widths = [1.0]
            self.places = [np.arange(len(self.names))]
            resistors, capacitors = [], []
        else:
            if not target.parts:
                raise ValueError("the circuit has no devices")
            self.names = target.nodes
            number = {name: place for place, name in enumerate(self.names)}
            known: dict[int, System] = {}  # equal devices share their equations
            for part in target.parts:
                if id(part.device) not in known:
                    known[id(part.device)] = System(part.device)
            self.systems = [known[id(part.device)] for part in target.parts]
            self.widths = [part.width for part in target.parts]
            self.places = [
                np.array([number[node] for node in part.nodes.values()]) for part in target.parts
            ]
            resistors = [(number[a], number[b], 1 / ohms) for a, b, ohms in target.resistors]
            capacitors = [(number[a], number[b], farads) for a, b, farads in target.capacitors]
        self.conductance, self.capacitance = (self.wire(parts) for parts in (resistors, capacitors))
        # The devices of a circuit are solved at the same time.
        count = min(len(self.systems), 4)
        self.each = ThreadPoolExecutor(count).map if count > 1 else map
        self.still = Memory(0.0, [Past() for _ in self.systems], np.zeros(len(self.names)))

    def wire(self, parts: Sequence[tuple[int, int, float]]) -> Array:
        """Return the matrix of the resistors or of the capacitors."""
        matrix = np.zeros((len(self.names), len(self.names)))
        for one, two, value in parts:
            matrix[[one, two], [one, two]] += value
            matrix[[one, two], [two, one]] -= value
        return matrix

    def equilibrium(self, volts: Array) -> Point:
        """Return the state without current: only the nodes with nothing but gates have voltage."""
        silent = (self.conductance == 0).all(axis=1)
        for system, places in zip(self.systems, self.places, strict=True):
            for name, place in zip(system.contacts, places, strict=True):
                silent[place] &= name in system.gates
        volts = np.where(silent, volts, 0.0)
        return Point(
            volts,
            [
                s.equilibrium(volts[places])
                for s, places in zip(self.systems, self.places, strict=True)
            ],
        )

    def paths(self, free: Mask) -> None:
        """Check that a constant current can leave each free node."""
        joined = self.conductance != 0
        for system, places in zip(self.systems, self.places, strict=True):
            silicon = [
                p
                for name, p in zip(system.contacts, places, strict=True)
                if name not in system.gates
            ]
            joined[np.ix_(silicon, silicon)] = True
        reached = ~free
        for _ in self.names:
            reached = reached | joined[:, reached].any(axis=1)
        if not reached.all():
            name = self.names[int(np.argmin(reached))]
            raise ValueError(f"the node {name} has no path to a voltage")

    def currents(self, point: Point, memory: Memory) -> Array:
        """Return the current that the voltages give to the circuit through each node, in A."""
        total = (self.conductance + memory.rate * self.capacitance) @ point.volts + memory.wires
        for system, width, places, inside, past in zip(
            self.systems, self.widths, self.places, point.insides, memory.insides, strict=True
        ):
            np.add.at(total, places, width * system.current(inside, past))
        return np.asarray(total)

    def linear(
        self, insides: list[Inside], frozen: bool, memory: Memory, free: Mask
    ) -> list[Linear]:
        """Solve the equations of each device around a point."""

        def work(number: int) -> Linear:
            system, moves = self.systems[number], free[self.places[number]]
            return system.linear(insides[number], frozen, memory.insides[number], moves)

        return list(self.each(work, range(len(insides))))

    def newton(
        self, volts: Array, free: Mask, guess: Point, memory: Memory, frozen: bool = True
    ) -> Point | None:
        """Solve all the equations from a close point, or return None if it does not converge.

        The nodes of ``free`` find their voltage, and the others have the one of ``volts``. With
        ``frozen`` the mobility stays constant in the first steps.
        """
        volts = np.where(free, guess.volts, volts)
        insides = [
            Inside(one.potential.copy(), one.electrons.copy(), one.holes.copy())
            for one in guess.insides
        ]
        for system, places, inside in zip(self.systems, self.places, insides, strict=True):
            system.boundary(volts[places], inside)
        wires = self.conductance + memory.rate * self.capacitance
        limit = 1e-3 if memory.rate else 1e-4
        before = np.inf
        tries = 30 if not memory.rate else 12 if frozen else 8
        for _ in range(tries):
            total: Array = wires @ volts + memory.wires
            slope = wires.copy()
            try:
                parts = self.linear(insides, frozen, memory, free)
                for width, places, part in zip(self.widths, self.places, parts, strict=True):
                    np.add.at(total, places, width * part.current)
                    np.add.at(slope, np.ix_(places, places), width * part.conductance)
                step = np.zeros(len(volts))
                if free.any():
                    step[free] = np.linalg.solve(slope[np.ix_(free, free)], -total[free])
            except (RuntimeError, FloatingPointError, np.linalg.LinAlgError):
                return None
            size, relative = float(np.abs(step).max()), 0.0
            changes = []
            for system, places, inside, past, part in zip(
                self.systems, self.places, insides, memory.insides, parts, strict=True
            ):
                full = np.zeros((3, system.size))
                full.ravel()[system.free] = part.change + part.response @ step[places]
                size = max(size, float(np.abs(full[0]).max()))
                for one, density in zip(full[1:], (inside.electrons, inside.holes), strict=True):
                    error = np.abs(one) / (np.abs(density) + system.floor(past))
                    relative = max(relative, float(error.max()))
                changes.append(full)
            if not np.isfinite(size + relative) or size > 100:
                return None
            damp = min(1.0, 0.5 / size) if size > 0 else 1.0
            volts = volts + damp * step
            for number, (system, places, full) in enumerate(
                zip(self.systems, self.places, changes, strict=True)
            ):
                old = insides[number]
                carriers = []
                for one, change in ((old.electrons, full[1]), (old.holes, full[2])):
                    # A density that matters can not fall to zero in one step.
                    least = np.where(
                        one > system.floor(memory.insides[number]), 0.01 * one, -np.inf
                    )
                    carriers.append(np.maximum(one + damp * change, least))
                insides[number] = Inside(old.potential + damp * full[0], *carriers)
                system.boundary(volts[places], insides[number])
            done = size < (1e-6 if memory.rate else 1e-7) and relative < limit
            # With very small currents the rounding does not let it go further.
            done |= before / 2 < size < 1e-5 and relative < 1e-3
            if done and not frozen:
                return Point(volts, insides)
            before = size
            frozen = frozen and not (size < 2e-3 and relative < 0.3)
        return None

    def charges(self, point: Point) -> list[Array]:
        """Return the charge of the contacts of each device."""
        return [s.charge(inside) for s, inside in zip(self.systems, point.insides, strict=True)]

    def memory(self, history: Sequence[tuple[float, Point, list[Array]]], size: float) -> Memory:
        """Prepare the derivative in time from the last points, for a step of this size.

        It is the formula of Gear with two points, or the one of Euler with only one.
        """
        if len(history) == 1:
            rate, weights = 1 / size, [-1 / size]
        else:
            ratio = size / (history[0][0] - history[1][0])
            rate = (1 + 2 * ratio) / (1 + ratio) / size
            weights = [-(1 + ratio) / size, ratio**2 / (1 + ratio) / size]
        points = [one[1] for one in history[:2]]
        insides = []
        for number in range(len(self.systems)):
            old = [point.insides[number] for point in points]
            insides.append(
                Past(
                    rate,
                    sum(w * one.electrons for w, one in zip(weights, old, strict=True)),
                    sum(w * one.holes for w, one in zip(weights, old, strict=True)),
                    sum(w * one[2][number] for w, one in zip(weights, history, strict=False)),
                )
            )
        volts = sum(w * point.volts for w, point in zip(weights, points, strict=True))
        return Memory(rate, insides, self.capacitance @ volts)

    def distance(self, one: Point, two: Point) -> float:
        """Return the largest difference between two points, in V.

        For the carriers it is the change of their part of the charge at each place.
        """
        sizes = [np.abs(one.volts - two.volts).max()]
        for system, a, b in zip(self.systems, one.insides, two.insides, strict=True):
            total = a.electrons + a.holes + system.neutral[0] + system.neutral[1]
            sizes.append(np.abs(a.potential - b.potential)[system.used].max())
            for new, old in ((a.electrons, b.electrons), (a.holes, b.holes)):
                sizes.append((np.abs(new - old) / total).max() * system.thermal)
        return float(max(sizes))

    def extend(self, points: Sequence[Point], weights: Sequence[float]) -> Point:
        """Combine points, the last one first, to guess the next one."""
        last = points[0]
        insides = []
        for inside in zip(*(point.insides for point in points), strict=True):
            carriers = []
            for values in ([one.electrons for one in inside], [one.holes for one in inside]):
                logs = [np.log(np.maximum(one, TINY)) for one in values]
                growth = np.sum(
                    [w * (one - logs[0]) for w, one in zip(weights, logs, strict=True)], 0
                )
                carriers.append(values[0] * np.exp(np.clip(growth, -5, 5)))
            potential = sum(w * one.potential for w, one in zip(weights, inside, strict=True))
            insides.append(Inside(np.asarray(potential), *carriers))
        volts = sum(w * point.volts for w, point in zip(weights, points, strict=True))
        return Point(np.asarray(volts), insides) if len(points) > 1 else last

    def move(self, points: list[Point], volts: Array, free: Mask, step: float) -> list[Point]:
        """Go from the last point to other voltages in small steps. Return the last two points."""
        begin = points[0].volts.copy()
        held = ~free
        distance = float(np.abs(volts - begin)[held].max(initial=0))
        done, part = 0.0, min(1.0, step / distance) if distance > 0 else 1.0
        while done < 1:
            goal = min(1.0, done + part)
            between = begin + goal * (volts - begin)
            guesses = [points[0]]
            if len(points) > 1:
                last = (points[0].volts - points[1].volts)[held]
                new = (between - points[0].volts)[held]
                ratio = float(last @ new) / max(float(last @ last), 1e-20)
                if 0 < ratio <= 2 and np.abs(new - ratio * last).max(initial=0) < 1e-9:
                    guesses.insert(0, self.extend(points, (1 + ratio, -ratio)))
            for guess in guesses:
                found = self.newton(between, free, guess, self.still)
                if found is not None:
                    break
            if found is None:
                part /= 2
                if part * max(distance, 1.0) < 1e-4:
                    where = ", ".join(
                        f"{name} = {volt:.4g} V"
                        for name, volt, one in zip(self.names, between, held, strict=True)
                        if one
                    )
                    raise ConvergenceError(f"no solution near {where}")
            else:
                points = [found, points[0]]
                done, part = goal, part * 1.5
        return points
