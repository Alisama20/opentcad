# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-24

First version of the package.

- `mosfet` makes a transistor, and `Device` any other device with `Box`, `Doping`, `Contact` and `lines`.
- `solve` finds the potential, the electrons, the holes and the currents for some voltages, and `sweep` a curve.
- `Silicon` and `Mobility` have the models of the material.
- `threshold` and `swing` describe a transistor from its curve.
- Comparisons with exact solutions, with DEVSIM, with a commercial solver and with the measured mobility.
- The transistor of the original report as an example, and another one with two gates.

[0.1.0]: https://github.com/Alisama20/opentcad/releases/tag/v0.1.0
