"""An inverter, the simplest logic gate: from the doping of its transistors to its speed.

There is no model of the transistor in between: the equations of the silicon of both transistors are
solved together with the ones of the circuit.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapezoid

import opentcad as tcad

IMAGES = Path(__file__).parents[1] / "docs" / "images"
LOAD = 2e-15  # the wire and the next gate, in F
BLUE, RED, GRAY = "#1c5cab", "#d1495b", "#6b7280"
RISE = 10e-12
SUPPLIES = (0.8, 1.0, 1.2, 1.4, 1.6)


def inverter():
    circuit = tcad.Circuit()
    nmos = tcad.mosfet(work_function=4.3, mesh=3)
    pmos = tcad.mosfet(work_function=5.0, kind="p", mesh=3)
    circuit.add(nmos, width=1, gate="input", drain="output")
    circuit.add(pmos, width=2, gate="input", drain="output", source="supply", bulk="supply")
    circuit.capacitor("output", "ground", LOAD)
    return circuit


def switch(supply):
    """Turn the input on and off. Return the signal, the mean delay and the energy."""
    half = 60e-12 if supply > 0.9 else 120e-12
    times = np.array([5e-12, 5e-12 + RISE, half, half + RISE])
    signal = tcad.transient(
        inverter(), 2 * half, input=(times, [0, supply, supply, 0]), supply=supply
    )
    output = signal.voltage["output"]
    side = output > supply / 2
    changes = np.flatnonzero(side[1:] != side[:-1])
    part = (supply / 2 - output[changes]) / (output[changes + 1] - output[changes])
    crossed = signal.time[changes] + part * np.diff(signal.time)[changes]
    delay = np.mean(crossed - times[::2] - RISE / 2)
    return signal, delay, supply * trapezoid(signal.current["supply"], signal.time)


def main():
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(switch, SUPPLIES))
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")

    volts = np.linspace(0, 1.2, 49)
    curve = tcad.sweep(inverter(), input=volts, supply=1.2)
    axes[0].plot(volts, curve.voltage["output"], color=BLUE, lw=2)
    axes[0].set(xlabel="input (V)", ylabel="output (V)", title="Constant voltages")

    signal, delay, _ = results[SUPPLIES.index(1.2)]
    axes[1].plot(signal.time * 1e12, signal.voltage["input"], color=GRAY, lw=1.5, label="input")
    axes[1].plot(signal.time * 1e12, signal.voltage["output"], color=BLUE, lw=2, label="output")
    axes[1].set(xlabel="time (ps)", ylabel="voltage (V)", ylim=(-0.25, 1.75))
    axes[1].set_title(f"With 1.2 V the output is {delay * 1e12:.0f} ps late")
    axes[1].legend(frameon=False, ncols=2, loc="upper center")

    delays, energies = (np.array([one[k] for one in results]) for k in (1, 2))
    axes[2].plot(delays * 1e12, energies * 1e15, "-o", color=RED, lw=2, ms=7)
    for supply, x, y in zip(SUPPLIES, delays * 1e12, energies * 1e15, strict=True):
        axes[2].annotate(f"{supply} V", (x, y), xytext=(8, 4), textcoords="offset points")
        print(f"supply {supply} V: delay {x:.1f} ps, energy {y:.2f} fJ")
    axes[2].set(xlabel="delay (ps)", ylabel="energy to go up and down (fJ)", ylim=0)
    axes[2].set_title("Faster costs more energy")
    axes[2].set_xlim(right=1.12 * delays.max() * 1e12)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "logic_gate.png", dpi=110)


if __name__ == "__main__":
    main()
