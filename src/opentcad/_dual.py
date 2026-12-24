"""Numbers that carry their derivatives, so that no model needs a derivative by hand."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Number = float | Array


class Dual:
    """Values with shape (n,) and their derivatives with shape (variables, n)."""

    __slots__ = ("slope", "value")
    __array_ufunc__ = None  # NumPy arrays leave the operations to this class

    def __init__(self, value: Array, slope: Array) -> None:
        """Join the values and the derivatives."""
        self.value, self.slope = value, slope

    def __add__(self, other: Dual | Number) -> Dual:
        """Add."""
        if isinstance(other, Dual):
            return Dual(self.value + other.value, self.slope + other.slope)
        return Dual(self.value + other, self.slope)

    __radd__ = __add__

    def __neg__(self) -> Dual:
        """Change the sign."""
        return Dual(-self.value, -self.slope)

    def __sub__(self, other: Dual | Number) -> Dual:
        """Subtract."""
        if isinstance(other, Dual):
            return Dual(self.value - other.value, self.slope - other.slope)
        return Dual(self.value - other, self.slope)

    def __rsub__(self, other: Number) -> Dual:
        """Subtract from a number."""
        return Dual(other - self.value, -self.slope)

    def __mul__(self, other: Dual | Number) -> Dual:
        """Multiply."""
        if isinstance(other, Dual):
            slope = self.slope * other.value + other.slope * self.value
            return Dual(self.value * other.value, slope)
        return Dual(self.value * other, self.slope * other)

    __rmul__ = __mul__

    def __truediv__(self, other: Dual | Number) -> Dual:
        """Divide."""
        if isinstance(other, Dual):
            return self * other.apply(1 / other.value, -1 / other.value**2)
        return Dual(self.value / other, self.slope / other)

    def __rtruediv__(self, other: Number) -> Dual:
        """Divide a number."""
        return self.apply(other / self.value, -other / self.value**2)

    def __pow__(self, power: float) -> Dual:
        """Raise to a constant power."""
        return self.apply(self.value**power, power * self.value ** (power - 1))

    def apply(self, value: Array, slope: Array) -> Dual:
        """Make a function of this number from its value and its derivative."""
        return Dual(value, self.slope * slope)


def log(x: Dual) -> Dual:
    """Natural logarithm."""
    return x.apply(np.log(x.value), 1 / x.value)


def bernoulli(x: Dual) -> Dual:
    """Return x / (exp(x) - 1)."""
    v = np.clip(x.value, -700, 700)
    small = np.abs(v) < 1e-3
    safe = np.where(small, 1.0, v)
    grown = np.expm1(safe)
    value = np.where(small, 1 - v / 2 + v**2 / 12, safe / grown)
    slope = np.where(small, -0.5 + v / 6, (1 - safe / grown * (grown + 1)) / grown)
    return x.apply(value, slope)
