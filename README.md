# opentcad

[![CI](https://github.com/Alisama20/opentcad/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/opentcad/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/opentcad)](https://pypi.org/project/opentcad/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Alisama20/opentcad/blob/main/examples/opentcad.ipynb)

**From the atoms of doping to the speed of a logic gate and the noise of a transistor, with a `pip install`.**

The programs that simulate semiconductor devices (TCAD) are usually commercial, and large. `opentcad` is a small one in Python. Choose the sizes, the doping and the metal of a transistor, or draw your own device with rectangles, and it solves the electric potential, the electrons and the holes in two dimensions. Then join your transistors in a circuit and follow them in time. It only needs NumPy and SciPy.

<img width="860" alt="The electrons in a transistor of 180 nm that is on, its current against the voltage of the gate for four metals, and its current against the voltage of the drain" src="docs/images/overview.png">

- **A transistor in one line**, of type n or p.
- **Your own device** with rectangles: diodes, resistors, capacitors, transistors with more than one gate.
- **Circuits**: logic gates and memory cells with the silicon of each transistor inside, without a model to fit.
- **Time and small waves**: delays, energies, capacitances and cut-off frequencies.
- **Noise**: thermal, shot and 1/f, and what one electron in a trap does to the current.
- **Silicon with published models** of its mobility, its gap and its defects, and each one can be turned off or changed.
- **Fast**: about 0.2 s for each voltage in a laptop.
- **Checked**: the curves of a commercial solver within 3 %, the same currents as another open simulator in six digits, exact solutions and measurements. See the [table](#accuracy).

## Installation

```bash
pip install opentcad
```

## Quick start

A transistor of 180 nm, with 3.5 nm of oxide and a metal of 4.3 eV:

```python
import numpy as np
import opentcad as tcad

transistor = tcad.mosfet(length=180, oxide=3.5, work_function=4.3)
curve = tcad.sweep(transistor, gate=np.linspace(-0.2, 1.2, 29), drain=0.05)

gate, current = curve.voltage["gate"], curve.current["drain"]  # in V, and in A for each um of width
current[-1]  # 7.53e-05
tcad.threshold(gate, current)  # 0.295, the voltage at which it turns on
tcad.swing(gate, current)  # 0.071, the voltage that divides the current by 10
```

`solve` gives what is inside:

```python
state = tcad.solve(transistor, gate=1.2, drain=1.2)
state.electrons  # a map in 1/cm3, on the lines transistor.x and transistor.y
state.potential  # another one in V
sideways, down = state.field  # in V/cm
```

These are the field that goes to the drain at a depth of 5 nm, the electrons below the gate, and what the metal of the gate changes. From 4.1 to 4.7 eV the current of the transistor that is off falls by a factor of 10⁸, and the one that is on only by 2.4:

<img width="860" alt="The field near the drain grows until 0.32 MV/cm. The electrons below the gate go from 3e13 to 1e20 in each cubic centimetre. The current that is on goes from 430 to 176 uA/um with the metal" src="docs/images/transistor.png">

## Your own device

A `Device` has the lines of its grid, boxes of silicon or of an insulator, doping and contacts. All the lengths are in nm. This is a diode:

```python
diode = tcad.Device(
    x=[0, 100],
    y=tcad.lines([0, 500, 1000], fine={500: 1}),  # lines each 1 nm at the junction
    boxes=[tcad.Box((0, 100), (0, 1000))],
    doping=[tcad.Doping(-1e17, y=(0, 500)), tcad.Doping(1e17, y=(500, 1000))],
    contacts={"p": tcad.Contact((0, 100), 0), "n": tcad.Contact((0, 100), 1000)},
)
tcad.sweep(diode, p=[0.4, 0.5, 0.6]).current["p"]  # 5.1e-13, 2.2e-11 and 9.7e-10
```

Why do the smallest transistors have a gate at both sides? In a short transistor the drain also moves the electrons, and one gate cannot stop them. The example [`two_gates.py`](examples/two_gates.py) draws a layer of 8 nm of silicon between two gates. It works at 30 nm, where the usual transistor never turns off:

<img width="860" alt="A transistor of 30 nm with one gate always conducts, and with two gates its current falls by a factor of ten each 69 mV. The voltage to divide the current by 10 against the length: with one gate it grows below 80 nm, and with two gates below 40 nm" src="docs/images/two_gates.png">

## Circuits and time

In a `Circuit` each contact goes to a node with a name, or to the ground. A node without a voltage finds its own. This is an inverter, the simplest logic gate:

```python
nmos = tcad.mosfet(work_function=4.3, mesh=2)  # a grid that is two times less fine
pmos = tcad.mosfet(work_function=5.0, kind="p", mesh=2)

inverter = tcad.Circuit()
inverter.add(nmos, width=1, gate="input", drain="output")
inverter.add(pmos, width=2, gate="input", drain="output", source="supply", bulk="supply")
inverter.capacitor("output", "ground", 2e-15)  # the wire and the next gate

curve = tcad.sweep(inverter, input=np.linspace(0, 1.2, 25), supply=1.2)
curve.voltage["output"]  # from 1.2 to 0 V
```

`transient` follows a circuit, or only one device, in time. A voltage is a number, two lists with times and voltages, or a function:

```python
signal = tcad.transient(inverter, 4e-11, input=([5e-12, 15e-12], [0, 1.2]), supply=1.2)
signal.time, signal.voltage["output"], signal.current["supply"]  # the output falls 12 ps later
```

It takes about 10 s. The example [`logic_gate.py`](examples/logic_gate.py) changes the voltage of the supply, and finds what each picosecond costs:

<img width="860" alt="The output of the inverter against its input, the output in time, 11 ps later than the input, and the energy against the delay for five voltages of the supply: from 2.9 fJ and 15.6 ps to 11.3 fJ and 10.1 ps" src="docs/images/logic_gate.png">

And [`memory_cell.py`](examples/memory_cell.py) finds how much noise a memory cell of six transistors can have without losing its bit [10]:

<img width="860" alt="The two curves of a memory cell that keeps its bit and of one that is read. The noise margin against the supply goes from 157 to 362 mV, and when it is read from 93 to 184 mV" src="docs/images/memory_cell.png">

`small_signal` gives the response to a small wave at each contact. With it, this is the cut-off frequency of the transistor:

```python
small = tcad.small_signal(tcad.solve(nmos, gate=1.2, drain=1.2), 1e6)  # at 1 MHz
charge = small.capacitance("gate", "gate")  # 1.15e-15, in F for each um of width
small.conductance("drain", "gate") / (2 * np.pi * charge)  # 5.4e+10 Hz
```

## Noise

The current of a transistor is never quiet. Its carriers move at random, and some of them stop in the traps of the oxide for a while. `noise` finds both effects in any device:

```python
transistor = tcad.mosfet(work_function=4.3, spacer=20)
state = tcad.solve(transistor, gate=0.8, drain=1.0)
found = tcad.noise(state, "drain", traps=1e17)  # traps in each cm3 and eV of the oxide

found.white  # 8.7e-24, thermal and shot noise in A2/Hz for each um of width
found.flicker  # 8.4e-17, the 1/f noise at 1 Hz
found.corner  # 9.7e+06 Hz, where both are equal
found([1e3, 1e6, 1e9])  # the noise at each frequency
found.step.min()  # -7.8e-08 A, what the current loses when one electron stops at the worst place
```

The thermal and the shot noise have no parameter. The 1/f noise comes from the traps [14], which can also slow the other carriers down [17], or from the mobility [16]. One more linear system gives the effect of an electron at all the points [15], so the noise is as fast as one more voltage.

For the noise of the traps there is a formula that everybody uses, with the slope of the current. It is only right for a long transistor with a low voltage at the drain. In this one of 180 nm the noise is up to two times higher:

<img width="860" alt="A map of the current that stops when one electron stops at each point: the worst places are below the gate, near the surface. The noise against the frequency for three gate voltages. The 1/f noise over the usual formula goes from 1.6 to 1.03 with 0.05 V at the drain, and from 1.9 to 1.15 with 1 V" src="docs/images/noise.png">

It is the example [`noise.py`](examples/noise.py). To find the density of traps from a measurement, see [flickernoise](https://github.com/Alisama20/flickernoise).

## Your own silicon

```python
cold = tcad.Silicon(temperature=250)
simple = tcad.Silicon(narrowing=False, mobility=tcad.Mobility(surface=False, constant=(1000, 400)))
tcad.solve(tcad.mosfet(work_function=4.3, silicon=cold), drain=1.0).current["drain"]  # 8.9e-11
```

At 27 °C the same transistor loses 17 times more. The models are:

| Model | What it is | Reference |
|---|---|---|
| `Mobility(impurities=True)` | the impurities stop the carriers | [1] |
| `Mobility(surface=True)` | the oxide stops them too: vibrations and roughness | [2] |
| `Mobility(saturation=True)` | the carriers have a maximum velocity | [3] |
| `Silicon(narrowing=True)` | the doping makes the gap smaller | [4] |
| `Silicon(lifetimes=...)` | electrons and holes disappear in the defects | [5] |

`mobility` can also be any function with the same arguments.

## Accuracy

| | Difference | Compared with |
|---|---|---|
| Current of a diode, from 0.2 to 0.5 V | 0.07 % | exact [6] |
| Field below a gate, from -1.5 to 2.5 V | 0.1 % | exact |
| Swing of a thin transistor with two gates, from 250 to 400 K | 0.5 % | exact |
| Current of a long transistor, from 0.3 to 2 V | 0.2 to 0.9 % | exact [7] |
| Current of transistors of 180 and 60 nm, from 0 to 1.2 V | 0.0001 % | DEVSIM, another simulator [8] |
| Six curves of a transistor of 180 nm, over nine decades of current | -3.0 to 2.3 % | a commercial solver |
| Capacitance of the gate of both, from 0 to 1.2 V | 0.0001 % | DEVSIM [8] |
| Current of the one of 60 nm while it turns on in 20 ps | 0.1 % | DEVSIM [8] |
| Response of a diode to a small wave | 1 % | exact [6] |
| Time that a diode needs to turn off | 1 to 3 % | exact [11] |
| Thermal noise of transistors without a current, with all the models | 10⁻⁸ | exact [12] |
| Noise of a diode, from -0.5 to 0.5 V | 0.2 % | exact [13] |
| Thermal noise of a long transistor, with 0.05 and 1 V at the drain | 0 to 0.3 % | exact |
| 1/f noise of the traps in one of 32 µm | -4 to -0.2 % | exact in the limit of a long one [14] |
| All the noises of transistors of 180 and 60 nm, and the largest step | 0.0001 % | with the maps of DEVSIM [8] |
| Mobility below the gate, fields up to 0.7 MV/cm | -6 to 2 % | measurements [9] |
| The same, 0.9 and 1.1 MV/cm | 11 and 25 % | measurements [9] |

The first three rows, the ones of the diode and the first one of the noise are in the [tests](tests). The others are [`pao_sah.py`](benchmarks/pao_sah.py), [`devsim_mosfet.py`](benchmarks/devsim_mosfet.py), [`long_noise.py`](benchmarks/long_noise.py), [`devsim_noise.py`](benchmarks/devsim_noise.py), [`commercial.py`](benchmarks/commercial.py) and [`mobility.py`](benchmarks/mobility.py). The comparison with DEVSIM has the same grid and a constant mobility in both programs, so it is about the equations and not about the models of silicon.

The one with the commercial solver has the complete models: impurities, surface, maximum velocity, gap and defects. Both programs have the same gap, affinity and lifetimes of silicon, and nothing is fitted to the curves. The transistor is the one of the [report](#the-report):

<img width="860" alt="The current against the gate and against the drain. The lines of opentcad go through the points of the commercial solver" src="docs/images/commercial.png">

| | `opentcad` | Commercial solver |
|---|---|---|
| Voltage at which it turns on | 0.052 V | 0.050 V |
| Voltage that divides the current by 10 | 71.4 mV | 71.4 mV |
| Current when it is on, with 1 V at the drain | 448 µA/µm | 459 µA/µm |
| Current when it is off, with 1 V at the drain | 2.32 µA/µm | 2.32 µA/µm |

## Limits

- The circuits have transistors, resistors, capacitors and voltages, but no coils. Each transistor is solved complete, so more than about ten need patience.
- The transistors have no capacitance at the sides of the gate, so a real gate is slower.
- The noise is the one of a device much slower than its cut-off frequency. A trapped electron is a line along the width: in a very narrow transistor a point can stop more current.
- The metal of `mosfet` touches the gate, so all the current enters at one point. For the noise, move it away with `spacer=20`.
- The electrons are classical. In a real transistor they stay about 1 nm away from the oxide, and it turns on some tens of mV later.
- Nothing crosses the oxide, and a strong field does not make new electrons, so there is no breakdown.
- With a strong field below the gate the mobility is too high, as the table says.
- The statistics are the ones of Boltzmann. They are not good above about 10¹⁹ carriers in each cm³.
- The devices are made of rectangles, and all the semiconductor is silicon.
- Currents below about 10⁻¹⁹ A/µm are only rounding errors.
- A piece of silicon without a contact of its type can keep many carriers, and then the solver may not converge.

[DEVSIM](https://devsim.org/) has any shape, three dimensions and your own equations, and [Charon](https://charon.sandia.gov/) is for large parallel computers.

## Examples

The [notebook](examples/opentcad.ipynb) has a short tour, and it also works [in the browser](https://colab.research.google.com/github/Alisama20/opentcad/blob/main/examples/opentcad.ipynb). [`transistor.py`](examples/transistor.py), [`two_gates.py`](examples/two_gates.py), [`logic_gate.py`](examples/logic_gate.py), [`memory_cell.py`](examples/memory_cell.py) and [`noise.py`](examples/noise.py) make the pictures of this page. They need Matplotlib: `pip install "opentcad[examples]"`.

[The method](docs/method.md) explains the equations and how the program solves them.

## The report

The report designs the transistor of 180 nm of this page with `opentcad`. It explains the physics, the grid, how to get each number from the curves, the choice of the metal, and the comparison with a commercial solver: [English](report-en.pdf), [Spanish](report-es.pdf).

One script, [`figures.py`](latex/figures.py), makes all its figures and numbers in about a minute. The sources are in [`latex`](latex). The version for the course was made with a commercial program.

## Contributing

Bugs, questions and new models are welcome in the [issues](https://github.com/Alisama20/opentcad/issues). A new model needs its paper and a known result to compare with. See [CONTRIBUTING.md](CONTRIBUTING.md).

## References

1. G. Masetti, M. Severi and S. Solmi, *IEEE Transactions on Electron Devices* **30**, 764 (1983).
2. C. Lombardi, S. Manzini, A. Saporito and M. Vanzi, *IEEE Transactions on Computer-Aided Design* **7**, 1164 (1988).
3. C. Canali, G. Majni, R. Minder and G. Ottaviani, *IEEE Transactions on Electron Devices* **22**, 1045 (1975).
4. J. W. Slotboom and H. C. de Graaff, *Solid-State Electronics* **19**, 857 (1976).
5. W. Shockley and W. T. Read, *Physical Review* **87**, 835 (1952); R. N. Hall, *Physical Review* **87**, 387 (1952).
6. W. Shockley, *Bell System Technical Journal* **28**, 435 (1949).
7. H. C. Pao and C. T. Sah, *Solid-State Electronics* **9**, 927 (1966).
8. J. E. Sanchez, *Journal of Open Source Software* **7**, 3898 (2022).
9. K. Chen, H. C. Wann, P. K. Ko and C. Hu, *IEEE Electron Device Letters* **17**, 202 (1996). The curve is equation 6.3.7 of C. Hu, [*Modern Semiconductor Devices for Integrated Circuits*](https://www.chu.berkeley.edu/modern-semiconductor-devices-for-integrated-circuits-chenming-calvin-hu-2010/), Pearson (2010).
10. E. Seevinck, F. J. List and J. Lohstroh, *IEEE Journal of Solid-State Circuits* **22**, 748 (1987).
11. R. H. Kingston, *Proceedings of the IRE* **42**, 829 (1954).
12. H. Nyquist, *Physical Review* **32**, 110 (1928).
13. W. Schottky, *Annalen der Physik* **362**, 541 (1918).
14. A. L. McWhorter, in *Semiconductor Surface Physics*, University of Pennsylvania Press (1957).
15. W. Shockley, J. A. Copeland and R. P. James, in *Quantum Theory of Atoms, Molecules and the Solid State*, Academic Press (1966).
16. F. N. Hooge, *Physics Letters A* **29**, 139 (1969).
17. G. Ghibaudo et al., *Physica Status Solidi A* **124**, 571 (1991).

## Author

**A. S. Amari Rabah**

Project began as part of the coursework for *Characterization, Simulation and Modeling of Electronic Nanodevices* — Master's Degree in Physics: Radiation, Nanotechnology, Particles and Astrophysics, University of Granada, Spain.

## License

[MIT](LICENSE)
