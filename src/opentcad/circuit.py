"""Circuits made of devices, resistors and capacitors."""

from __future__ import annotations

from dataclasses import dataclass

from .device import Device

GROUND = "ground"


@dataclass(frozen=True)
class Part:
    """A device in a circuit: its width in um, and the node of each contact."""

    device: Device
    width: float
    nodes: dict[str, str]


class Circuit:
    """Devices joined by wires. Each node has a name, and ``ground`` is always at zero.

    >>> from opentcad import Circuit, mosfet
    >>> inverter = Circuit()
    >>> inverter.add(mosfet(work_function=4.3), gate="input", drain="output")
    >>> pull = mosfet(work_function=5.0, kind="p")
    >>> inverter.add(pull, width=2, gate="input", drain="output", source="supply", bulk="supply")
    >>> inverter.capacitor("output", "ground", 1e-15)
    >>> inverter.nodes
    ['ground', 'input', 'output', 'supply']
    """

    def __init__(self) -> None:
        """Make a circuit without parts."""
        self.parts: list[Part] = []
        self.resistors: list[tuple[str, str, float]] = []
        self.capacitors: list[tuple[str, str, float]] = []

    def add(self, device: Device, *, width: float = 1.0, **nodes: str) -> None:
        """Add a device of some width in um. A contact without a node goes to the ground."""
        if not width > 0:
            raise ValueError("the width has to be positive")
        for name in nodes:
            if name not in device.contacts:
                raise ValueError(
                    f"the device has no contact {name}: it has {', '.join(device.contacts)}"
                )
        self.parts.append(
            Part(device, width, {name: nodes.get(name, GROUND) for name in device.contacts})
        )

    def resistor(self, one: str, two: str, ohms: float) -> None:
        """Join two nodes with a resistor."""
        if not ohms > 0:
            raise ValueError("a resistor has to be positive")
        self.resistors.append((one, two, ohms))

    def capacitor(self, one: str, two: str, farads: float) -> None:
        """Join two nodes with a capacitor, for example the one of a wire."""
        if not farads > 0:
            raise ValueError("a capacitor has to be positive")
        self.capacitors.append((one, two, farads))

    @property
    def nodes(self) -> list[str]:
        """The names of the nodes, in alphabetical order after the ground."""
        names = {node for part in self.parts for node in part.nodes.values()}
        names |= {node for one, two, _ in self.resistors + self.capacitors for node in (one, two)}
        return [GROUND, *sorted(names - {GROUND})]
