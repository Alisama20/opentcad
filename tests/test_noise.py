"""Noise of a device against exact results."""

import numpy as np
import pytest

import opentcad as tcad
from opentcad.physics import CHARGE, VACUUM

MOBILITY = (1000.0, 400.0)


def silicon(lifetime=1e9):
    return tcad.Silicon(
        narrowing=False,
        lifetimes=(lifetime, lifetime),
        mobility=tcad.Mobility(surface=False, saturation=False, constant=MOBILITY),
    )


SIMPLE = silicon()
ENERGY = CHARGE * SIMPLE.thermal  # kT in J


def bar():
    """Return a resistor of 0.2 um by 1 um, and its conductance for each um of width."""
    device = tcad.Device(
        x=[0, 50, 200],
        y=np.linspace(0, 1000, 8),
        boxes=[tcad.Box((0, 200), (0, 1000))],
        doping=[tcad.Doping(1e17)],
        contacts={"top": tcad.Contact((0, 200), 0), "bottom": tcad.Contact((0, 200), 1000)},
        silicon=SIMPLE,
    )
    return device, CHARGE * 1e17 * MOBILITY[0] * 0.2e-4


@pytest.mark.parametrize("volts", [0.0, 0.1, 1.0])
def test_resistor(volts):
    # Nyquist (1928) and Hooge (1969). The lines of the grid are far apart: it does not matter.
    device, conductance = bar()
    found = tcad.noise(tcad.solve(device, top=volts), "top", hooge=1e-4)
    electrons = 1e17 * 0.2e-4 * 1e-4 * 1e-4  # in 1 um of width
    assert found.white == pytest.approx(4 * ENERGY * conductance, rel=1e-3)
    assert found.flicker == pytest.approx(
        1e-4 * (conductance * volts) ** 2 / electrons, rel=1e-3, abs=1e-40
    )
    assert found([1, 1e30]) == pytest.approx([found.white + found.flicker, found.white])


@pytest.mark.parametrize("kind", ["n", "p"])
@pytest.mark.parametrize("gate", [0.4, 1.2])
def test_transistor_without_current(kind, gate):
    # The theorem of Nyquist is exact for any device in equilibrium, also with all the models.
    sign, work = (1, 4.3) if kind == "n" else (-1, 5.0)
    state = tcad.solve(tcad.mosfet(work_function=work, kind=kind, mesh=3), gate=sign * gate)
    conductance = tcad.small_signal(state, 1e-3).conductance("drain", "drain")
    found = tcad.noise(state, "drain", traps=1e18, hooge=1e-3)
    assert found.white == pytest.approx(4 * ENERGY * conductance, rel=1e-8)
    # Without a current there is nothing that the traps can change.
    assert found.corner < 1e-6


@pytest.mark.parametrize("volts", [-0.5, 0.05, 0.3, 0.5])
def test_diode(volts):
    # Schottky (1918): 2 q I, and at a low voltage the carriers cross in both directions. The
    # current goes through the defects, so this is also a test of their noise.
    device = tcad.Device(
        x=[0, 100],
        y=tcad.lines([0, 1000, 2000], {1000: 2, 0: 40, 2000: 40}),
        boxes=[tcad.Box((0, 100), (0, 2000))],
        doping=[tcad.Doping(-1e17, y=(0, 1000)), tcad.Doping(5e16, y=(1000, 2000))],
        contacts={"p": tcad.Contact((0, 100), 0), "n": tcad.Contact((0, 100), 2000)},
        silicon=silicon(1e-9),
    )
    state = tcad.solve(device, p=volts)
    current = state.current["p"]
    exact = 2 * CHARGE * current / np.tanh(volts / 2 / SIMPLE.thermal)
    found = [tcad.noise(state, name).white for name in ("p", "n")]
    assert found == pytest.approx([exact, exact], rel=2e-3)


def charged(extra=0.0, column=0, row=0):
    """Return a transistor, with a charge in one of the cells of its grid."""
    x = tcad.lines([0, 80, 100, 200, 300, 320, 400], {100: 6, 200: 8, 300: 6}, 0.4)
    y = np.concatenate([np.linspace(-3, 0, 4)[:-1], tcad.lines([0, 60, 300], {0: 1, 60: 10}, 0.3)])
    doping = [
        tcad.Doping(-1e17),
        tcad.Doping(5e18, (0, 100), (0, 60)),
        tcad.Doping(5e18, (300, 400), (0, 60)),
        tcad.Doping(extra, (x[column], x[column + 1]), (y[row], y[row + 1])),
    ]
    contacts = {
        "gate": tcad.Contact((100, 300), -3, 4.3),
        "source": tcad.Contact((0, 80), 0),
        "drain": tcad.Contact((320, 400), 0),
        "bulk": tcad.Contact((0, 400), 300),
    }
    boxes = [tcad.Box((0, 400), (0, 300)), tcad.Box((100, 300), (-3, 0), 3.9)]
    return tcad.Device(x, y, boxes, doping, contacts, SIMPLE)


@pytest.mark.parametrize("volts", [{"gate": 0.4, "drain": 0.05}, {"gate": 1.0, "drain": 0.6}])
@pytest.mark.parametrize(("place", "row"), [(110, 3), (200, 3), (280, 3), (200, 6)])
def test_step_of_an_electron(volts, place, row):
    # One system gives the effect of an electron at each point. Here it is moved by hand.
    device = charged()
    step = tcad.noise(tcad.solve(device, **volts), "drain").step
    column = int(np.searchsorted(device.x, place))
    small = 1e14
    area = np.diff(device.x)[column] * np.diff(device.y)[row] * 1e-14
    less, more = (
        tcad.solve(charged(sign * small, column, row), **volts).current["drain"] for sign in (1, -1)
    )
    by_hand = (more - less) / (2 * small * area * 1e-4)
    found = step[row : row + 2, column : column + 2].mean()  # each corner has a quarter
    assert found == pytest.approx(by_hand, rel=2e-3)
    assert found < 0
    assert np.all(step[0] == 0)  # the metal of the gate hides the charge


@pytest.mark.parametrize("kind", ["n", "p"])
def test_long_transistor(kind):
    # With a low voltage at the drain the channel is uniform, and the known formulas are exact:
    # McWhorter (1957), its version with scattering (Ghibaudo, 1991), and Hooge.
    length, oxide, drain, traps, scattering, hooge = 8000.0, 5.0, 0.01, 1e17, 1e4, 1e-5
    sign, work, mobility = (1, 4.4, 1000) if kind == "n" else (-1, 5.0, 400)
    device = tcad.mosfet(length, oxide, work, kind=kind, silicon=SIMPLE, mesh=2)
    state = tcad.solve(device, gate=sign * 1.5, drain=sign * drain)
    current = abs(state.current["drain"])
    slope = tcad.small_signal(state, 1e-3).conductance("drain", "gate")
    capacitance = 3.9 * VACUUM / (oxide * 1e-7)
    area = length * 1e-7 * 1e-4  # for 1 um of width
    level = CHARGE**2 * traps * SIMPLE.thermal / (1e8 * area * capacitance**2)
    only = tcad.noise(state, "drain", traps=traps).flicker
    assert only == pytest.approx(level * slope**2, rel=0.01)
    both = tcad.noise(state, "drain", traps=traps, scattering=scattering).flicker
    more = scattering * mobility * capacitance * current
    assert both == pytest.approx(level * (abs(slope) + more) ** 2, rel=0.01)
    found = tcad.noise(state, "drain", hooge=hooge).flicker
    exact = hooge * CHARGE * mobility * current * drain / (length * 1e-7) ** 2
    assert found == pytest.approx(exact, rel=0.01)


def test_traps_at_some_places():
    state = tcad.solve(charged(), gate=0.8, drain=0.05)
    every = tcad.noise(state, "drain", traps=1e17)
    halves = [
        tcad.noise(state, "drain", traps=lambda x, y, side=side: 1e17 * ((x < 200) == side))
        for side in (True, False)
    ]
    assert every.flicker == pytest.approx(sum(one.flicker for one in halves))
    assert every.white == halves[0].white
    # With fewer states for the electrons to go to, there is less noise.
    slow = tcad.noise(state, "drain", traps=1e17, decay=2e8)
    assert slow.flicker == pytest.approx(every.flicker / 2)
    assert every.corner == pytest.approx(every.flicker / every.white)


def test_upright_insulator():
    # The same resistor with an insulator above or at one side has the same noise.
    found = []
    for turned in (False, True):
        spans = [((0, 300), (0, 100)), ((0, 300), (-5, 0))]
        ends = [(0, (0, 100)), (300, (0, 100)), ((0, 300), -5)]
        if turned:
            spans, ends = ([(y, x) for x, y in one] for one in (spans, ends))
        lines = [np.linspace(0, 300, 13), np.concatenate([[-5, -2.5], np.linspace(0, 100, 21)])]
        works = (None, None, 4.05)
        device = tcad.Device(
            *(lines[::-1] if turned else lines),
            [tcad.Box(*spans[0]), tcad.Box(*spans[1], 3.9)],
            [tcad.Doping(1e17)],
            {n: tcad.Contact(*e, w) for n, e, w in zip("abg", ends, works, strict=True)},
            SIMPLE,
        )
        state = tcad.solve(device, b=0.1)
        found.append(tcad.noise(state, "b", traps=1e17, scattering=1e4, hooge=1e-5))
    assert found[0].flicker == pytest.approx(found[1].flicker, rel=1e-6)
    assert found[0].white == pytest.approx(found[1].white, rel=1e-6)


def test_wrong_inputs():
    state = tcad.solve(charged(), gate=0.8, drain=0.05)
    for name in ("gate", "top"):
        with pytest.raises(ValueError, match="it has source, drain, bulk"):
            tcad.noise(state, name)
    for options in ({"decay": 0}, {"hooge": -1}, {"scattering": -1}):
        with pytest.raises(ValueError, match="the parameters of the noise"):
            tcad.noise(state, "drain", **options)
    for traps in (-1.0, lambda x, y: x - 200):
        with pytest.raises(ValueError, match="the density of traps"):
            tcad.noise(state, "drain", traps=traps)
