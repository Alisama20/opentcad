"""Why the small transistors have more than one gate."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import opentcad as tcad

IMAGES = Path(__file__).parent.parent / "docs" / "images"
BLUE, RED = "#2a78d6", "#d1495b"
LENGTHS = (20, 25, 30, 40, 55, 80, 120, 180)


def two_gates(length, layer=8.0, oxide=2.0, side=30.0):
    """Return a thin layer of silicon with a gate at each side."""
    end = 2 * side + length
    under = (side, side + length)
    inside = tcad.lines([0, layer], {0: 0.3, layer: 0.3})
    return tcad.Device(
        x=tcad.lines([0, *under, end], dict.fromkeys(under, 1.0)),
        y=np.concatenate([[-oxide, -oxide / 2], inside, [layer + oxide / 2, layer + oxide]]),
        boxes=[
            tcad.Box((0, end), (0, layer)),
            tcad.Box(under, (-oxide, 0), permittivity=3.9),
            tcad.Box(under, (layer, layer + oxide), permittivity=3.9),
        ],
        doping=[tcad.Doping(1e20, (0, side)), tcad.Doping(1e20, (side + length, end))],
        contacts={
            "gate": tcad.Contact(under, -oxide, work_function=4.6),
            "back": tcad.Contact(under, layer + oxide, work_function=4.6),
            "source": tcad.Contact(0, (0, layer)),
            "drain": tcad.Contact(end, (0, layer)),
        },
    )


def main():
    swings, curves = {"one": [], "two": []}, {}
    for length in LENGTHS:
        one = tcad.mosfet(
            length, oxide=2, substrate=1e18, source=1e20, junction=30, contact=60, mesh=1.5
        )
        for name, device, names, begin in (
            ("one", one, ["gate"], -0.6),
            ("two", two_gates(length), ["gate", "back"], -0.1),
        ):
            gate = np.arange(begin, 0.81, 0.05)
            curve = tcad.sweep(device, drain=0.7, **dict.fromkeys(names, gate))
            current = curve.current["drain"]
            curves[name, length] = gate, current
            # Between these currents the transistor turns on.
            part = (current > 1e-12) & (current < 1e-7)
            slope = np.polyfit(gate[part], np.log10(current[part]), 1)[0] if part.sum() > 2 else 0
            swings[name].append(1e3 / slope if slope else np.nan)
        print(f"{length} nm: {swings['one'][-1]:.0f} and {swings['two'][-1]:.0f} mV", flush=True)

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for name, color, text in (("one", RED, "one gate"), ("two", BLUE, "two gates")):
        for length, style in ((30, "-"), (120, "--")):
            gate, current = curves[name, length]
            left.semilogy(gate, current * 1e6, style, color=color, lw=2,
                          label=f"{text}, {length} nm")  # fmt: skip
        right.plot(LENGTHS, swings[name], "o-", color=color, lw=2, label=text)
    left.set(xlabel="gate (V)", ylabel="current (µA/µm)", ylim=(1e-7, 1e4))
    left.legend(frameon=False, loc="lower right", fontsize=9)
    limit = 1e3 * np.log(10) * tcad.Silicon().thermal
    right.axhline(limit, color="0.5", ls=":", lw=1.5)
    right.annotate(f"limit at 27 °C: {limit:.1f} mV", (180, limit), (0, -12), ha="right",
                   textcoords="offset points", color="0.35")  # fmt: skip
    right.set(xlabel="length of the channel (nm)", ylabel="mV to divide the current by 10",
              xlim=0, ylim=(40, 200))  # fmt: skip
    right.legend(frameon=False)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "two_gates.png", dpi=110)


if __name__ == "__main__":
    main()
