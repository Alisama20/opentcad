"""All the figures and numbers of the report.

The figures go to ``latex/figs``, and the numbers to ``latex/numbers.tex``, which both versions of
the report read. After it, ``latexmk -pdf main.tex main_en.tex`` makes them.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import opentcad as tcad

HERE = Path(__file__).parent
FIGURES = HERE / "figs"
# The gap, the affinity and the lifetimes of the commercial solver.
SILICON = tcad.Silicon(gap=1.10821, affinity=4.0727, lifetimes=(8e-6, 2.4e-6))
METALS = {"One": 4.08, "Two": 4.30, "Three": 4.50, "Four": 4.70}  # work functions in eV
SUPPLY = 1.2
CONSTANT = 1e-7 / 0.18  # 0.1 uA times W/L, in A for each um
BLUES = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
RED = "#d1495b"
GRAY = "0.55"
GATE = "$V_G$ (V)"
DRAIN = "$I_D$ (µA/µm)"


def transistor(metal=4.08, mesh=1.0, length=180):
    """Return the transistor of the report with the metal of a gate, in eV."""
    return tcad.mosfet(length=length, oxide=3.5, work_function=metal, silicon=SILICON, mesh=mesh)


def scientific(value):
    """Return a number as LaTeX, with two digits."""
    digits, power = f"{value:.1e}".split("e")
    return rf"\ensuremath{{{digits}\times10^{{{int(power)}}}}}"


def describe(low, high, gate):
    """Return the numbers of a transistor from its currents at 0.05 and 1 V."""
    swings = [1e3 * tcad.swing(gate[one > 1e-16], one[one > 1e-16]) for one in (low, high)]
    constant = [tcad.threshold(gate, current, at=CONSTANT) for current in (low, high)]
    off = high[np.abs(gate).argmin()]
    return {
        "VT": f"{tcad.threshold(gate, low):.3f}",
        "VTconstant": f"{constant[0]:.3f}",
        "SSlow": f"{swings[0]:.1f}",
        "SShigh": f"{swings[1]:.1f}",
        "ION": f"{1e6 * high[-1]:.0f}",
        "IOFF": f"{1e6 * off:.2f}",
        "IOFFamps": scientific(off),
        "ratio": f"{high[-1] / off:.0f}",
        "ratioPower": scientific(high[-1] / off),
        "DIBL": f"{1e3 * (constant[0] - constant[1]) / 0.95:.0f}",
    }


def analytical():
    """Return the threshold of the textbook, with the same constants as the program."""
    doping, vacuum, charge = 1e17, 8.8541878e-14, 1.602177e-19
    fermi = SILICON.thermal * np.log(doping / float(SILICON.intrinsic(np.array([doping]))[0]))
    flat = METALS["One"] - SILICON.middle - fermi
    oxide = 3.9 * vacuum / 3.5e-7
    depletion = np.sqrt(4 * charge * 11.7 * vacuum * doping * fermi) / oxide
    return {
        "middle": f"{SILICON.middle:.3f}",
        "fermi": f"{fermi:.3f}",
        "flat": f"{flat:.3f}",
        "oxide": f"{1e7 * oxide:.2f}e-7",
        "depletion": f"{depletion:.3f}",
        "VTtextbook": f"{flat + 2 * fermi + depletion:.3f}",
        "VTtangent": f"{flat + 2 * fermi + depletion + 0.025:.3f}",
    }


def save(fig, name):
    """Write a figure as a PDF."""
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)


def draw_mesh(device):
    """Draw the grid, and a detail of it at the drain."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
    for ax in axes:
        ax.vlines(device.x, 0, 500, color=BLUES[2], lw=0.35)
        ax.vlines(device.x[(device.x >= 200) & (device.x <= 380)], -3.5, 0, color=BLUES[2], lw=0.35)
        ax.hlines(device.y[device.y >= 0], 0, 580, color=BLUES[2], lw=0.35)
        ax.hlines(device.y[device.y < 0], 200, 380, color=BLUES[2], lw=0.35)
        ax.fill_between([200, 380], -3.5, 0, color="#f2c46d", lw=0, zorder=0)
        for start, end in ((0, 200), (380, 580)):
            ax.fill_between([start, end], 0, 70, color="#d8e6f7", lw=0, zorder=0)
        ax.set(xlabel="$x$ (nm)", ylabel="$y$ (nm)")
    axes[0].set(xlim=(-5, 585), ylim=(505, -15))
    axes[1].set(xlim=(350, 400), ylim=(30, -5))
    save(fig, "mesh")


def draw_doping():
    """Draw the doping below the source and along the surface."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), layout="constrained")
    depth, side = np.linspace(0, 200, 2001), np.linspace(0, 580, 2001)
    axes[0].semilogy(depth, np.where(depth < 70, 5e18 - 1e17, 1e17), color=BLUES[2], lw=2)
    axes[0].set(xlabel="$y$ (nm)", ylabel="$|N_D-N_A|$ (cm$^{-3}$)", ylim=(3e16, 2e19))
    axes[0].text(35, 8e18, "n$^+$", ha="center")
    axes[0].text(135, 1.6e17, "p", ha="center")
    source = (side < 200) | (side > 380)
    axes[1].plot(side, np.where(source, 5e18 - 1e17, -1e17), color=BLUES[2], lw=2)
    axes[1].set_yscale("symlog", linthresh=1e16)
    axes[1].set(xlabel="$x$ (nm)", ylabel="$N_D-N_A$ (cm$^{-3}$)", ylim=(-2e18, 9e19))
    for x, y, name in ((100, 1e19, "n$^+$"), (290, -5e17, "p"), (480, 1e19, "n$^+$")):
        axes[1].text(x, y, name, ha="center", va="center")
    save(fig, "doping")


def draw_low(gate, current):
    """Draw the current with 0.05 V at the drain, and the tangent that gives the threshold."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
    threshold = tcad.threshold(gate, current)
    slope = np.gradient(current, gate).max()
    line = np.array([threshold, threshold + 0.35])
    axes[0].plot(gate, current * 1e6, color=BLUES[2], lw=2)
    axes[0].plot(line, slope * (line - threshold) * 1e6, "--", color=RED)
    axes[0].plot(threshold, 0, "o", color=RED, ms=5)
    axes[0].annotate("$V_T$", (threshold, 0), (-4, 5), textcoords="offset points", ha="right")
    axes[0].set(xlabel=GATE, ylabel=DRAIN, ylim=(-7, None))
    axes[1].semilogy(gate, current * 1e6, color=BLUES[2], lw=2)
    axes[1].axhline(CONSTANT * 1e6, color=GRAY, lw=1, ls=":")
    axes[1].set(xlabel=GATE, ylabel=DRAIN)
    save(fig, "transfer_low")


def draw_transfer(gate, low, high):
    """Draw the currents with 0.05 and 1 V at the drain."""
    fig, ax = plt.subplots(figsize=(5.2, 3.1), layout="constrained")
    ax.semilogy(gate, low * 1e6, color=BLUES[0], lw=2, label="$V_D=0.05$ V")
    ax.semilogy(gate, high * 1e6, color=BLUES[2], lw=2, label="$V_D=1$ V")
    off = high[np.abs(gate).argmin()] * 1e6
    for x, y, name, where in (
        (0, off, r"$I_{\mathrm{OFF}}$", (-8, 6)),
        (SUPPLY, high[-1] * 1e6, r"$I_{\mathrm{ON}}$", (-4, 6)),
    ):
        ax.plot(x, y, "o", color=RED, ms=6)
        ax.annotate(name, (x, y), where, textcoords="offset points", ha="right")
    ax.set(xlabel=GATE, ylabel=DRAIN, ylim=(1e-8, 5e3))
    ax.legend(frameon=False, loc="lower right")
    save(fig, "transfer")


def draw_output(outputs):
    """Draw the current against the voltage of the drain."""
    fig, ax = plt.subplots(figsize=(5.2, 3.1), layout="constrained")
    for (volts, (drain, current)), color in zip(outputs.items(), BLUES, strict=True):
        ax.plot([0, *drain], [0, *current * 1e6], color=color, lw=2)
        ax.annotate(f"$V_G={volts}$ V", (SUPPLY, current[-1] * 1e6), (-2, -11), ha="right",
                    textcoords="offset points", va="center", fontsize=9)  # fmt: skip
    ax.set(xlabel="$V_D$ (V)", ylabel=DRAIN, xlim=(0, SUPPLY), ylim=0)
    save(fig, "output")


def draw_field(device):
    """Draw the field 2 nm below the surface when the transistor is on, and return its maximum."""
    middle, depth = (device.x[1:] + device.x[:-1]) / 2, (device.y[1:] + device.y[:-1]) / 2
    inside = depth > 0
    lateral, vertical = (
        np.array([np.interp(2, depth[inside], column) for column in np.abs(part[inside]).T]) / 1e6
        for part in tcad.solve(device, gate=SUPPLY, drain=SUPPLY).field
    )
    total = np.hypot(lateral, vertical)
    fig, ax = plt.subplots(figsize=(5.2, 3.1), layout="constrained")
    ax.plot(middle, total, color=BLUES[0], lw=5, label=r"$|\mathcal{E}|$")
    ax.plot(middle, lateral, color=BLUES[2], lw=1.8, label=r"$|\mathcal{E}_x|$")
    ax.plot(middle, vertical, color=RED, lw=1.8, ls="--", label=r"$|\mathcal{E}_y|$")
    ax.set(xlabel="$x$ (nm)", ylabel="MV/cm", xlim=(150, 430), ylim=0)
    ax.legend(frameon=False, loc="upper center")
    save(fig, "field")
    right = middle > 290
    best = int(np.flatnonzero(right)[total[right].argmax()])
    return {
        "field": f"{total[best]:.2f}",
        "fieldLateral": f"{lateral[best]:.2f}",
        "fieldPlace": f"{middle[best]:.0f}",
        "fieldSource": f"{total[~right].max():.2f}",
    }


def draw_electrons(device):
    """Draw the electrons below the gate, and return some of them."""
    fig, ax = plt.subplots(figsize=(5.2, 3.1), layout="constrained")
    first = int(np.flatnonzero(device.y >= 0)[0])
    column = int(np.abs(device.x - 290).argmin())
    found = {}
    for name, volts, color in zip(("Off", "Near", "On"), (-0.1, 0.05, 1.0), BLUES[1:], strict=True):
        density = tcad.solve(device, gate=volts, drain=0.05).electrons[first:, column]
        ax.semilogy(device.y[first:], density, color=color, lw=2, label=f"$V_G={volts}$ V")
        found[f"electrons{name}"] = scientific(density[0])
        if name == "On":
            found["layer"] = f"{np.interp(-density[0] / 10, -density, device.y[first:]):.1f}"
    ax.set(xlabel="$y$ (nm)", ylabel="$n$ (cm$^{-3}$)", xlim=(0, 60), ylim=(1e4, 1e21))
    ax.legend(frameon=False)
    save(fig, "electrons")
    return found


def draw_metals(gate, curves, numbers):
    """Draw what the metal of the gate changes."""
    fig, ax = plt.subplots(figsize=(5.2, 3.1), layout="constrained")
    for (name, metal), color in zip(METALS.items(), BLUES, strict=True):
        ax.semilogy(gate, curves[name][1], color=color, lw=2, label=rf"$\Phi_M={metal:.2f}$ eV")
    ax.axvline(0, color=GRAY, lw=1, ls=":")
    ax.set(xlabel=GATE, ylabel="$I_D$ (A/µm)", ylim=(1e-15, 3e-3))
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    save(fig, "metals")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), layout="constrained")
    metal = list(METALS.values())
    ratio = [high[-1] / high[np.abs(gate).argmin()] for _, high in curves.values()]
    axes[0].semilogy(metal, ratio, "o-", color=BLUES[2], lw=2)
    axes[0].set(xlabel=r"$\Phi_M$ (eV)", ylabel=r"$I_{\mathrm{ON}}/I_{\mathrm{OFF}}$")
    axes[1].plot(
        metal, [float(numbers[f"VT{name}"]) for name in METALS], "o-", color=BLUES[2], lw=2
    )
    axes[1].set(xlabel=r"$\Phi_M$ (eV)", ylabel="$V_T$ (V)", ylim=0)
    save(fig, "ratio")


def compare(gate, low, high, outputs, table):
    """Draw the curves with the points of the commercial solver, and return the differences."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained")
    known = [table[:70][table[:70, 1] == drain, 2] for drain in (0.05, 1.0)]
    pairs = [(axes[0], gate, low, known[0], BLUES[0]), (axes[0], gate, high, known[1], BLUES[2])]
    for (volts, (drain, current)), color in zip(outputs.items(), BLUES, strict=True):
        points = table[70:][table[70:, 0] == volts, 2]
        pairs.append((axes[1], drain, current, points, color))
    worst = 0
    for ax, volts, current, points, color in pairs:
        ax.plot(volts, current * 1e6, color=color, lw=2)
        ax.plot(volts[::2], points[::2] * 1e6, "o", color=RED, mfc="none", ms=4)
        worst = max(worst, 100 * np.abs(current / points - 1).max())
    axes[0].set_yscale("log")
    axes[0].set(xlabel=GATE, ylabel=DRAIN)
    axes[1].set(xlabel="$V_D$ (V)", ylabel=DRAIN, xlim=(0, 1.25), ylim=0)
    save(fig, "commercial")
    return {f"{key}Other": text for key, text in describe(*known, gate).items()} | {
        "worst": f"{worst:.0f}"
    }


def solve_finer():
    """Return the currents off and on, with 1 V at the drain, in a grid with half the distances."""
    return tcad.sweep(transistor(mesh=0.5), gate=[0, SUPPLY], drain=1.0).current["drain"]


def solve_longer(gate):
    """Return the swing of a transistor with a channel of 1 um, in V."""
    current = tcad.sweep(transistor(length=1000), gate=gate, drain=0.05).current["drain"]
    return tcad.swing(gate, current)


def main():
    """Make everything."""
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    table = np.loadtxt(HERE.parent / "benchmarks" / "commercial.csv", delimiter=",", skiprows=1)
    gate = table[:35, 0]
    base = transistor()

    def transfer(metal):
        device = transistor(metal)
        return [
            tcad.sweep(device, gate=gate, drain=drain).current["drain"] for drain in (0.05, 1.0)
        ]

    def output(volts):
        drain = table[70:][table[70:, 0] == volts, 1]
        return drain, tcad.sweep(base, drain=drain, gate=volts).current["drain"]

    levels = (0.3, 0.6, 0.9, 1.2)
    with ThreadPoolExecutor(4) as pool:
        finer = pool.submit(solve_finer)
        longer = pool.submit(solve_longer, gate[gate < 0.2])
        transfers = pool.map(transfer, METALS.values())
        outputs = dict(zip(levels, pool.map(output, levels), strict=True))
        curves = dict(zip(METALS, transfers, strict=True))
        low, high = curves["One"]
        change = np.abs(
            np.array([high[np.abs(gate).argmin()], high[-1]]) / finer.result() - 1
        ).max()

    numbers = describe(low, high, gate) | analytical()
    for name, pair in curves.items():
        every = describe(*pair, gate)
        numbers |= {key + name: every[key] for key in ("VT", "ION", "IOFFamps", "ratioPower")}
    numbers |= {
        "nodes": f"{len(base.x) * len(base.y)}",
        "columns": f"{len(base.x)}",
        "rows": f"{len(base.y)}",
        "mesh": f"{100 * change:.1f}",
        "SSlong": f"{1e3 * longer.result():.1f}",
        "loss": f"{100 * (1 - curves['Four'][1][-1] / high[-1]):.0f}",
    }
    draw_mesh(base)
    draw_doping()
    draw_low(gate, low)
    draw_transfer(gate, low, high)
    draw_output(outputs)
    draw_metals(gate, curves, numbers)
    numbers |= draw_field(base) | draw_electrons(base) | compare(gate, low, high, outputs, table)
    lines = [rf"\newcommand{{\num{key}}}{{{text}}}" for key, text in numbers.items()]
    (HERE / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
