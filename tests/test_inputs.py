"""Properties of silicon, numbers from curves, and wrong inputs."""

import numpy as np
import pytest

import opentcad as tcad
from opentcad.simulate import _System

BLOCK = tcad.Box((0, 10), (0, 10))
OXIDE = tcad.Box((0, 10), (-2, 0), 3.9)
BOTTOM = {"bottom": tcad.Contact((0, 10), 10)}


def make(boxes=(BLOCK, OXIDE), doping=(), contacts=BOTTOM, x=(0, 5, 10), y=(-2, 0, 5, 10)):
    return tcad.Device(x, y, boxes, doping, contacts)


def test_silicon():
    silicon = tcad.Silicon()
    # Green (1990): a gap of 1.1246 eV and 1.08e10 electrons in each cm3, with the same densities.
    assert silicon.width == pytest.approx(1.1246, abs=2e-4)
    assert tcad.Silicon(narrowing=False).intrinsic(0) == pytest.approx(1.07e10, rel=0.01)
    assert silicon.intrinsic(1e19) > 4 * silicon.intrinsic(1e15)
    assert tcad.Silicon(temperature=400).intrinsic(0) > 100 * silicon.intrinsic(0)
    assert silicon.lifetime(0, np.array([1e16]))[0] == pytest.approx(0.5e-5)


def test_mobility():
    def value(carrier, doping, along=0.0, across=1.0, depth=1.0, **options):
        one = np.ones(1)
        mobility = tcad.Mobility(**options)
        return mobility(carrier, along * one, across * one, doping * one, depth * one, 300.0)[0]

    # Limits of Masetti (1983), and a resistivity that everybody knows: 1 ohm cm with 4.9e15.
    assert value(0, 1e10) == pytest.approx(1417, rel=1e-3)
    assert value(1, 1e10) == pytest.approx(470.5, rel=1e-3)
    assert value(0, 1e20) == pytest.approx(63, abs=5)
    assert 1 / (1.602e-19 * 4.9e15 * value(0, 4.9e15)) == pytest.approx(1, rel=0.1)
    # The velocity has a limit, and the surface makes the carriers slower.
    assert value(0, 1e10, along=1e7) * 1e7 == pytest.approx(1.07e7, rel=0.01)
    assert value(1, 1e10, along=1e8) * 1e8 == pytest.approx(8.37e6, rel=0.01)
    assert value(0, 1e17, across=1e6, depth=0) < value(0, 1e17, across=1e5, depth=0) < 800
    assert value(0, 1e17, across=1e6, depth=1) == pytest.approx(value(0, 1e17), rel=1e-6)
    assert value(0, 1e17, constant=(5, 6), surface=False, saturation=False) == 5


def test_lines():
    grid = tcad.lines([0, 40, 100], {40: 1, 0: 10, 100: 10})
    assert {0, 40, 100} <= set(grid)
    steps = np.diff(grid)
    assert steps.min() == pytest.approx(1, rel=0.2)
    assert np.all(steps < 12)
    assert np.all(np.abs(np.diff(np.log(steps))) < 0.4)


def test_threshold():
    volts = np.linspace(0, 2, 201)
    current = 1e-4 * np.maximum(0, volts - 0.45) + 1e-12
    assert tcad.threshold(volts, current) == pytest.approx(0.45, abs=1e-6)
    assert tcad.threshold(-volts, -current) == pytest.approx(-0.45, abs=1e-6)
    leak = 1e-12 * 10 ** (volts / 0.07)
    assert tcad.threshold(volts, leak, at=1e-9) == pytest.approx(0.21)
    assert tcad.swing(volts, leak) == pytest.approx(0.07)
    assert tcad.swing(-volts, -leak) == pytest.approx(0.07)


@pytest.mark.parametrize(
    ("arguments", "options"),
    [(([0, 1], [0, 1]), {}), (([0, 1, 2], [0, 1]), {}), (([0, 1, 2], [1, 2, 3]), {"at": 9})],
)
def test_wrong_curves(arguments, options):
    with pytest.raises(ValueError, match=r"the voltage and the current|does not reach"):
        tcad.threshold(*arguments, **options)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"kind": "x"}, "is n or p"),
        ({"length": 0}, "have to be positive"),
        ({"junction": 600}, "have to be positive"),
        ({"spacer": 300}, "spacer"),
    ],
)
def test_wrong_transistor(options, message):
    with pytest.raises(ValueError, match=message):
        tcad.mosfet(**options)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"x": (0, 0, 10)}, "have to grow"),
        ({"x": (0,)}, "at least 2"),
        ({"doping": [tcad.Doping(1e17, (0, 3))]}, "the doping has an edge in x = 3"),
        ({"boxes": [tcad.Box((0, 10), (2, 10))]}, "the box has an edge in y = 2"),
        ({"contacts": {}}, "at least one contact"),
    ],
)
def test_wrong_device(options, message):
    with pytest.raises(ValueError, match=message):
        make(**options)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"boxes": [OXIDE]}, "no silicon"),
        ({"contacts": {"a": tcad.Contact((0, 10), 20)}}, "does not touch"),
        ({"contacts": {**BOTTOM, "b": tcad.Contact(0, 10)}}, "touches another"),
        ({"contacts": {"a": tcad.Contact((0, 10), 10, 4.1)}}, "it has no work function"),
        ({"contacts": {**BOTTOM, "g": tcad.Contact((0, 10), -2)}}, "it needs a work function"),
        ({"contacts": {"g": tcad.Contact((0, 10), -2, 4.1)}}, "contact on the silicon"),
    ],
)
def test_wrong_contacts(options, message):
    with pytest.raises(ValueError, match=message):
        tcad.solve(make(**options))


@pytest.mark.parametrize(
    ("voltage", "message"),
    [
        ({"gate": 1}, "no contact gate: it has bottom"),
        ({"bottom": np.zeros((2, 2))}, "numbers or lists"),
        ({"bottom": []}, "numbers or lists"),
        ({"bottom": np.nan}, "finite"),
    ],
)
def test_wrong_voltages(voltage, message):
    with pytest.raises(ValueError, match=message):
        tcad.sweep(make(), **voltage)


def test_depth_with_two_gates():
    def gate(begin):
        return tcad.Box((begin, begin + 10), (-2, 0), 3.9)

    device = tcad.Device(
        x=np.arange(0, 101, 10),
        y=[-2, 0, 2, 50],
        boxes=[tcad.Box((0, 100), (0, 50)), gate(10), gate(80)],
        doping=[],
        contacts={"bulk": tcad.Contact((0, 100), 50)},
    )
    depth = _System(device).depth[:10] * 1e7  # the first row of cells, 1 nm below the surface
    aside = np.array([5, 0, 5, 15, 25, 25, 15, 5, 0, 5])
    np.testing.assert_allclose(depth, np.hypot(aside, 1))
