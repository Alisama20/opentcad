# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [0.3.0] - 2026-12-24

The noise of any device.

- `noise` gives the thermal, the shot and the 1/f noise of the current of a contact. The 1/f noise comes from the traps of the insulators or from the mobility.
- `Noise.step` is a map: how much the current changes when one electron stops at each point.
- New comparisons for the noise: exact solutions and DEVSIM.
- New example: the noise of a transistor of 180 nm, and where the usual formula is wrong.
- The types of the package are now visible for the programs that check them.

## [0.2.0] - 2026-12-24

The devices move in time, and they work together in circuits.

- `transient` follows a device or a circuit in time, with steps that change alone.
- `small_signal` gives the conductances and the capacitances of a device at a frequency.
- `Circuit` joins devices, resistors and capacitors. `sweep` and `transient` accept one.
- `Curve.states` has the state of each device at the end. `Curve.last` is the first one.
- New comparisons in time and with small waves: exact solutions of a diode, and DEVSIM.
- New examples: a logic gate, and the noise margin of a memory cell.
- The report is new: `latex/figures.py` makes all its figures and numbers with this package.

## [0.1.0] - 2026-12-24

First version of the package.

- `mosfet` makes a transistor, and `Device` any other device with `Box`, `Doping`, `Contact` and `lines`.
- `solve` finds the potential, the electrons, the holes and the currents for some voltages, and `sweep` a curve.
- `Silicon` and `Mobility` have the models of the material.
- `threshold` and `swing` describe a transistor from its curve.
- Comparisons with exact solutions, with DEVSIM, with a commercial solver and with the measured mobility.
- The transistor of the original report as an example, and another one with two gates.

[0.3.0]: https://github.com/Alisama20/opentcad/releases/tag/v0.3.0
[0.2.0]: https://github.com/Alisama20/opentcad/releases/tag/v0.2.0
[0.1.0]: https://github.com/Alisama20/opentcad/releases/tag/v0.1.0
