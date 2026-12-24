"""The transistor of the original report against a commercial solver.

``commercial.csv`` has the currents of that solver in A for each um of width. Both programs have the
same transistor, the same kinds of models, and the same gap, affinity and lifetimes of silicon.
Nothing is fitted to the curves.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import opentcad as tcad

HERE = Path(__file__).parent
IMAGES = HERE.parent / "docs" / "images"
SILICON = tcad.Silicon(gap=1.10821, affinity=4.0727, lifetimes=(8e-6, 2.4e-6))
BLUES = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
RED = "#d1495b"


def main():
    device = tcad.mosfet(length=180, oxide=3.5, work_function=4.08, silicon=SILICON)
    table = np.loadtxt(HERE / "commercial.csv", delimiter=",", skiprows=1)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    # The first curves change the gate with a constant drain, and the others the opposite.
    for column, (ax, fixed, colors) in enumerate(
        zip(axes, ((0.05, 1.0), (0.3, 0.6, 0.9, 1.2)), (BLUES[1::2], BLUES), strict=True)
    ):
        moved, still = ("gate", "drain") if column == 0 else ("drain", "gate")
        rows = table[:70] if column == 0 else table[70:]
        for value, color in zip(fixed, colors, strict=True):
            known = rows[rows[:, 1 - column] == value]
            volts = known[:, column]
            current = tcad.sweep(device, **{moved: volts, still: value}).current["drain"]
            error = 100 * (current / known[:, 2] - 1)
            print(f"{still} {value} V: from {error.min():+.1f} to {error.max():+.1f} %", flush=True)
            if column == 0:
                found, other = (
                    (tcad.threshold(volts, one), 1e3 * tcad.swing(volts, one))
                    for one in (current, known[:, 2])
                )
                print(f"  threshold {found[0]:.3f} and {other[0]:.3f} V")
                print(f"  swing {found[1]:.1f} and {other[1]:.1f} mV")
            ax.plot(volts, current * 1e6, color=color, lw=2, label=f"{still} {value} V")
            ax.plot(volts[::2], known[::2, 2] * 1e6, "o", color=RED, mfc="none", ms=5)
        ax.plot([], [], "o", color=RED, mfc="none", ms=5, label="commercial solver")
        ax.set(xlabel=f"{moved} (V)", ylabel="current (µA/µm)")
    axes[0].set_yscale("log")
    axes[0].legend(frameon=False, loc="lower right")
    axes[1].set(xlim=(0, 1.25), ylim=(0, 560))
    axes[1].legend(frameon=False, loc="upper left", ncols=3, fontsize=8.5)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "commercial.png", dpi=110)


if __name__ == "__main__":
    main()
