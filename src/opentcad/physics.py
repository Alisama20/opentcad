"""Properties of silicon and of the insulators, from published measurements."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]

CHARGE = 1.602176634e-19  # C
BOLTZMANN = 8.617333262e-5  # eV/K
VACUUM = 8.8541878128e-14  # F/cm


@dataclass(frozen=True)
class Mobility:
    """Speed of the electrons and holes for each field, in cm2/(V s).

    It has three parts, and each one can be turned off: the impurities (Masetti et al., 1983), the
    surface below the oxide (Lombardi et al., 1988) and the largest velocity (Canali et al., 1975).
    With a number in ``constant`` the mobility of electrons and holes is always that pair.
    """

    impurities: bool = True
    surface: bool = True
    saturation: bool = True
    constant: tuple[float, float] | None = None

    def __call__(
        self, carrier: int, along: Any, across: Any, doping: Array, depth: Array, temperature: float
    ) -> Any:
        """Return the mobility of the electrons (carrier 0) or of the holes (carrier 1).

        ``along`` is the size of the gradient of the quasi-Fermi level and ``across`` the field
        normal to the oxide, both in V/cm. ``doping`` is in 1/cm3, and ``depth`` is the distance to
        the oxide in cm.
        """
        hot = temperature / 300
        if self.constant is not None:
            result: Any = np.full(doping.shape, float(self.constant[carrier]))
        else:
            result = (1417 * hot**-2.5, 470.5 * hot**-2.2)[carrier] * np.ones(doping.shape)
        if self.impurities and self.constant is None:
            result = self._masetti(carrier, doping, result)
        if self.surface:
            result = 1 / (1 / result + self._lombardi(carrier, across, doping, depth, hot))
        if self.saturation:
            fastest = (1.07e7 * hot**-0.87, 8.37e6 * hot**-0.52)[carrier]
            power = (1.109 * hot**0.66, 1.213 * hot**0.17)[carrier]
            result = result * (1 + (result * along / fastest) ** power) ** (-1 / power)
        return result

    @staticmethod
    def _masetti(carrier: int, doping: Array, lattice: Array) -> Array:
        """Return the mobility between the impurities."""
        low, low2, step, start, middle, high, one, two = (
            (52.2, 52.2, 43.4, 0.0, 9.68e16, 3.43e20, 0.680, 2.0),
            (44.9, 0.0, 29.0, 9.23e16, 2.23e17, 6.10e20, 0.719, 2.0),
        )[carrier]
        found = low * np.exp(-start / doping) + (lattice - low2) / (1 + (doping / middle) ** one)
        return np.asarray(found - step / (1 + (high / doping) ** two))

    @staticmethod
    def _lombardi(carrier: int, across: Any, doping: Array, depth: Array, hot: float) -> Any:
        """Return the inverse of the mobility at the surface: phonons and roughness."""
        first, second, power, rough = (
            (4.75e7, 580.0, 0.125, 5.82e14),
            (9.925e6, 2947.0, 0.0317, 2.0546e14),
        )[carrier]
        phonons = 1 / (first / across + second * doping**power * across ** (-1 / 3) / hot)
        # Only the carriers close to the oxide feel it: the effect falls to 1/e in 10 nm.
        return (phonons + across**2 / rough) * np.exp(-depth / 1e-6)


@dataclass(frozen=True)
class Silicon:
    """Silicon at a temperature in K. The energies are in eV and the lifetimes in s.

    ``gap`` and ``affinity`` are the values at this temperature without doping. If ``gap`` is None
    it follows the measured change with the temperature.
    """

    temperature: float = 300.0
    gap: float | None = None
    affinity: float = 4.05
    permittivity: float = 11.7
    narrowing: bool = True
    lifetimes: tuple[float, float] = (1e-5, 3e-6)
    mobility: Callable[..., Any] = field(default_factory=Mobility)

    @property
    def thermal(self) -> float:
        """Thermal voltage, in V."""
        return BOLTZMANN * self.temperature

    @property
    def width(self) -> float:
        """Energy of the gap without doping, in eV."""
        if self.gap is not None:
            return self.gap
        return 1.17 - 4.73e-4 * self.temperature**2 / (self.temperature + 636)

    @property
    def states(self) -> tuple[float, float]:
        """Effective densities of states of both bands, in 1/cm3."""
        hot = (self.temperature / 300) ** 1.5
        return 2.86e19 * hot, 3.10e19 * hot

    @property
    def middle(self) -> float:
        """Energy from the vacuum to the Fermi level of silicon without doping, in eV."""
        electrons, holes = self.states
        return float(self.affinity + self.width / 2 + self.thermal / 2 * np.log(electrons / holes))

    def intrinsic(self, doping: ArrayLike) -> Array:
        """Return the density of electrons in silicon without a net charge, in 1/cm3.

        The doping makes the gap narrower (Slotboom and de Graaff, 1976).
        """
        doping = np.asarray(doping, dtype=float)
        change = np.zeros_like(doping)
        if self.narrowing:
            size = np.log(np.maximum(doping, 1.0) / 1e17)
            change = 9e-3 * (size + np.sqrt(size**2 + 0.5))
        electrons, holes = self.states
        gap = self.width - change
        return np.asarray(np.sqrt(electrons * holes) * np.exp(-gap / 2 / self.thermal))

    def lifetime(self, carrier: int, doping: Array) -> Array:
        """Return the time until a carrier disappears in a defect, in s."""
        return self.lifetimes[carrier] / (1 + doping / 1e16)
