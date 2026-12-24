"""The noise of a transistor of 180 nm: where it begins, how it sounds, and the usual formula."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

import opentcad as tcad
from opentcad.physics import CHARGE, VACUUM

IMAGES = Path(__file__).parents[1] / "docs" / "images"
BLUES = ["#86b6ef", "#3987e5", "#0d366b"]
RED = "#d1495b"
LENGTH, OXIDE, WIDTH = 180.0, 3.5, 1.0  # nm, nm and um
TRAPS = 1e17  # 1/(cm3 eV)


def formula(state):
    """Return the 1/f noise at 1 Hz that the slope of the current gives, for each um."""
    slope = tcad.small_signal(state, 1.0).conductance("drain", "gate")
    capacitance = 3.9 * VACUUM / (OXIDE * 1e-7)
    level = CHARGE**2 * TRAPS * state.device.silicon.thermal / 1e8
    return slope**2 * level / (LENGTH * 1e-7 * 1e-4 * capacitance**2)


def draw_steps(ax, state):
    """Draw how much of the current stops when an electron stops at each point."""
    device = state.device
    share = -100 * tcad.noise(state, "drain").step / (state.current["drain"] * WIDTH)
    picture = ax.pcolormesh(
        device.x, device.y, np.where(np.isnan(state.potential), np.nan, np.maximum(share, 1e-4)),
        cmap="Blues", norm=LogNorm(0.01, 0.3), shading="gouraud",
    )  # fmt: skip
    ax.plot([200, 380], [0, 0], color=RED, lw=1.5)
    ax.text(290, 1, "surface of the silicon", ha="center", va="top", color="white", fontsize=8)
    ax.fill_between([200, 380], -9, -OXIDE, color="0.35", lw=0)
    ax.text(290, -11, "gate", ha="center", va="bottom", color="0.2")
    ax.text(192, 50, "source", ha="right", color="0.3")
    ax.text(388, 50, "drain", ha="left", color="0.3")
    ax.set(xlim=(150, 430), ylim=(60, -20), xlabel="x (nm)", ylabel="depth (nm)")
    ax.figure.colorbar(picture, ax=ax, label="current that stops (%)", pad=0.02, extend="both")
    return share[device.y >= 0][0].max()


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    device = tcad.mosfet(LENGTH, OXIDE, work_function=4.3, spacer=20)
    fig, (left, center, right) = plt.subplots(
        1, 3, figsize=(12, 3.5), layout="constrained", width_ratios=[1.25, 1, 1]
    )
    most = draw_steps(left, tcad.solve(device, gate=0.4, drain=1.0))
    print(f"one electron stops up to {most:.2f} % of the current of a width of {WIDTH:g} um")

    frequency = np.logspace(2, 10, 200)
    for gate, color in zip((0.4, 0.8, 1.2), BLUES, strict=True):
        found = tcad.noise(tcad.solve(device, gate=gate, drain=1.0), "drain", traps=TRAPS)
        center.loglog(frequency, found(frequency), color=color, lw=2, label=f"gate {gate} V")
        center.plot(found.corner, 2 * found.white, "o", color=color, mec="white", ms=8)
        print(
            f"gate {gate} V: 1/f noise {found.flicker:.2e} at 1 Hz, white noise {found.white:.2e}"
            f" A2/Hz/um, equal at {found.corner / 1e6:.1f} MHz"
        )
    center.set(xlabel="frequency (Hz)", ylabel="noise of the current (A²/Hz/µm)")
    center.legend(frameon=False)

    gate = np.arange(0.2, 1.21, 0.1)
    for drain, color in ((0.05, BLUES[0]), (1.0, BLUES[2])):
        ratio = []
        for volts in gate:
            state = tcad.solve(device, gate=volts, drain=drain)
            ratio.append(tcad.noise(state, "drain", traps=TRAPS).flicker / formula(state))
        right.plot(gate, ratio, "-o", color=color, lw=2, ms=5, label=f"drain {drain} V")
        print(f"drain {drain} V: the simulation over the formula", np.round(ratio, 2))
    right.axhline(1, color="0.5", lw=1, ls="--")
    right.text(gate[0], 0.97, "the formula", color="0.4", va="top")
    right.set(xlabel="gate (V)", ylabel="1/f noise over the formula", ylim=(0.8, None))
    right.legend(frameon=False)
    fig.savefig(IMAGES / "noise.png", dpi=110)


if __name__ == "__main__":
    main()
