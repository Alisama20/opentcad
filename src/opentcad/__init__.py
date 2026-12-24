"""Transistors, diodes and other semiconductor devices, alone or in a circuit."""

from ._system import ConvergenceError
from .circuit import Circuit
from .device import Box, Contact, Device, Doping, lines, mosfet
from .fluctuations import Noise, noise
from .measure import swing, threshold
from .physics import Mobility, Silicon
from .simulate import (
    Admittance,
    Curve,
    Signal,
    State,
    small_signal,
    solve,
    sweep,
    transient,
)

__version__ = "0.3.0"

__all__ = [
    "Admittance",
    "Box",
    "Circuit",
    "Contact",
    "ConvergenceError",
    "Curve",
    "Device",
    "Doping",
    "Mobility",
    "Noise",
    "Signal",
    "Silicon",
    "State",
    "lines",
    "mosfet",
    "noise",
    "small_signal",
    "solve",
    "sweep",
    "swing",
    "threshold",
    "transient",
]
