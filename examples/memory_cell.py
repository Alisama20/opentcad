"""A memory cell of six transistors: how much noise it can have without losing its bit.

The cell has two inverters, and the output of each one is the input of the other. The curve of one
inverter and the same curve with the axes changed make two holes. The noise margin is the side of
the largest square inside of them (Seevinck et al., IEEE J. Solid-State Circuits 22, 748, 1987).
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import opentcad as tcad

IMAGES = Path(__file__).parents[1] / "docs" / "images"
BLUE, RED, GRAY = "#1c5cab", "#d1495b", "#6b7280"
SUPPLIES = (0.4, 0.6, 0.8, 1.0, 1.2)


def half(reading):
    """Make one half of the cell, with the transistor that joins it to the wire of the bit."""
    nmos = tcad.mosfet(work_function=4.3, mesh=3)
    pmos = tcad.mosfet(work_function=5.0, kind="p", mesh=3)
    circuit = tcad.Circuit()
    circuit.add(nmos, width=0.4, gate="input", drain="output")
    circuit.add(pmos, width=0.2, gate="input", drain="output", source="supply", bulk="supply")
    word = "supply" if reading else "ground"
    circuit.add(nmos, width=0.2, gate=word, drain="supply", source="output")
    return circuit


def margin(volts, output):
    """Return the side of the largest square between a curve and its reflection, in V."""
    # Two corners of the square are on a line with a slope of 1, one on each curve.
    up = np.linspace(0, volts[-1], 1001)
    curve = np.interp(up, (output - volts)[::-1], volts[::-1])
    reflection = np.interp(up, volts - output, output)
    return max(0.0, float((curve - reflection).max()))


def run(job):
    supply, reading = job
    volts = np.linspace(0, supply, 49)
    output = tcad.sweep(half(reading), input=volts, supply=supply).voltage["output"]
    return volts, output, margin(volts, output)


def main():
    jobs = list(product(SUPPLIES, (False, True)))
    with ProcessPoolExecutor(3) as pool:
        results = dict(zip(jobs, pool.map(run, jobs), strict=True))
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    for ax, reading, title in zip(
        axes, (False, True), ("It keeps the bit", "Reading"), strict=False
    ):
        volts, output, side = results[1.2, reading]
        ax.plot(volts, output, color=BLUE, lw=2)
        ax.plot(output, volts, color=RED, lw=2)
        ax.set(xlabel="one side of the cell (V)", ylabel="the other side (V)")
        ax.set_title(f"{title}: margin of {side * 1e3:.0f} mV")
        ax.set_aspect("equal")
    for reading, color, label in ((False, BLUE, "it keeps the bit"), (True, RED, "reading")):
        sides = [1e3 * results[supply, reading][2] for supply in SUPPLIES]
        axes[2].plot(SUPPLIES, sides, "-o", color=color, lw=2, ms=6, label=label)
        print(
            label,
            [f"{supply} V: {side:.0f} mV" for supply, side in zip(SUPPLIES, sides, strict=True)],
        )
    axes[2].set(xlabel="supply (V)", ylabel="noise margin (mV)", ylim=0)
    axes[2].legend(frameon=False)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "memory_cell.png", dpi=110)


if __name__ == "__main__":
    main()
