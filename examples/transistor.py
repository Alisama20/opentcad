"""A transistor of 180 nm: its currents, its electrons, its field, and the metal of its gate."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import opentcad as tcad

IMAGES = Path(__file__).parent.parent / "docs" / "images"
BLUES = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
RED = "#d1495b"
METALS = (4.1, 4.3, 4.5, 4.7)  # work functions in eV
SUPPLY = 1.2


def draw_electrons(ax, state):
    """Draw the density of electrons, and where the parts of the transistor are."""
    device = state.device
    below = device.y >= 0
    density = np.log10(np.maximum(state.electrons[below], 1e8))
    picture = ax.pcolormesh(
        device.x, device.y[below], density, cmap="Blues", vmin=8, vmax=20, shading="gouraud"
    )
    ax.fill_between([200, 380], -14, -3.5, color="0.35", lw=0)
    ax.fill_between([200, 380], -3.5, 0, color="#f2c46d", lw=0)
    for x, y, text, color in (
        (290, -20, "gate", "0.2"),
        (100, 35, "source", "white"),
        (480, 35, "drain", "white"),
        (290, 100, "silicon", "0.35"),
    ):
        ax.text(x, y, text, ha="center", va="bottom" if y < 0 else "center", color=color)
    ax.set(xlim=(60, 520), ylim=(150, -45), xlabel="x (nm)", ylabel="depth (nm)")
    ax.figure.colorbar(picture, ax=ax, label="log$_{10}$ electrons (cm$^{-3}$)", pad=0.02)


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    base = tcad.mosfet(work_function=METALS[1])
    gate = np.linspace(-0.2, SUPPLY, 15)
    slow = tcad.sweep(base, gate=gate, drain=0.05)
    threshold = tcad.threshold(gate, slow.current["drain"])
    swing = 1e3 * tcad.swing(gate, slow.current["drain"])
    print(f"threshold {threshold:.2f} V, {swing:.0f} mV to divide the current by 10")

    fig, (left, center, right) = plt.subplots(
        1, 3, figsize=(12, 3.5), layout="constrained", width_ratios=[1.25, 1, 1]
    )
    draw_electrons(left, tcad.solve(base, gate=SUPPLY, drain=SUPPLY))
    on, off = [], []
    for metal, color in zip(METALS, BLUES, strict=True):
        curve = tcad.sweep(tcad.mosfet(work_function=metal), gate=gate, drain=1.0)
        current = curve.current["drain"]
        off.append(np.exp(np.interp(0, gate, np.log(current))))
        on.append(current[-1])
        center.semilogy(gate, current * 1e6, color=color, lw=2, label=f"{metal} eV")
        print(f"metal of {metal} eV: {on[-1] * 1e6:.0f} uA/um on, {off[-1]:.1e} A/um off")
    center.set(xlabel="gate (V)", ylabel="current (µA/µm)", ylim=(1e-9, 2e3))
    center.legend(title="gate metal", frameon=False, loc="lower right")
    drain = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1, SUPPLY])
    for volts, color in zip((0.6, 0.8, 1.0, 1.2), BLUES, strict=True):
        curve = tcad.sweep(base, drain=drain, gate=volts)
        right.plot(drain, curve.current["drain"] * 1e6, color=color, lw=2)
        end = curve.current["drain"][-1] * 1e6
        right.annotate(f"gate {volts} V", (SUPPLY, end), (-4, -12), color="0.3", ha="right",
                       textcoords="offset points", va="center")  # fmt: skip
    right.set(xlabel="drain (V)", ylabel="current (µA/µm)", xlim=(0, SUPPLY), ylim=0)
    fig.savefig(IMAGES / "overview.png", dpi=110)

    fig, (left, center, right) = plt.subplots(1, 3, figsize=(12, 3.4), layout="constrained")
    middle = (base.x[1:] + base.x[:-1]) / 2
    first = np.flatnonzero(base.y >= 0)[0]
    deep = np.searchsorted(base.y, 5)
    for volts, color in zip((0.05, 0.6, SUPPLY), BLUES[1:], strict=True):
        sideways, _ = tcad.solve(base, gate=SUPPLY, drain=volts).field
        left.plot(middle, -sideways[deep] / 1e6, color=color, lw=2, label=f"{volts} V")
    left.set(xlim=(180, 400), xlabel="x (nm)", ylabel="field to the drain (MV/cm)")
    left.legend(title="drain", frameon=False, loc="upper left", bbox_to_anchor=(0.12, 1))
    column = np.argmin(np.abs(base.x - 290))
    depth = base.y[first:]
    for volts, color in zip((0.0, 0.3, SUPPLY), BLUES[1:], strict=True):
        state = tcad.solve(base, gate=volts, drain=0.05)
        center.semilogy(depth, state.electrons[first:, column], color=color, lw=2,
                        label=f"{volts} V")  # fmt: skip
    center.set(xlim=(0, 40), ylim=(1e6, 1e20), xlabel="depth (nm)", ylabel="electrons (cm$^{-3}$)")
    center.legend(title="gate", frameon=False)
    right.semilogx(np.array(off), np.array(on) * 1e6, "-", color=BLUES[1], lw=2)
    right.semilogx(np.array(off), np.array(on) * 1e6, "o", color=RED, ms=7)
    for metal, x, y in zip(METALS, off, on, strict=True):
        right.annotate(f"{metal} eV", (x, y * 1e6), (8, -10), textcoords="offset points",
                       ha="left", color="0.3")  # fmt: skip
    right.set(xlabel="current when it is off (A/µm)", ylabel="current when it is on (µA/µm)",
              xlim=(1e-16, 1e-4), ylim=(0, 500))  # fmt: skip
    fig.savefig(IMAGES / "transistor.png", dpi=110)


if __name__ == "__main__":
    main()
