"""Comparison with exact solutions."""

import numpy as np
import pytest

import opentcad as tcad
from opentcad.physics import CHARGE, VACUUM

# Without the effects that the formulas do not have.
SIMPLE = tcad.Silicon(
    narrowing=False,
    lifetimes=(1e9, 1e9),
    mobility=tcad.Mobility(surface=False, saturation=False, constant=(1000, 400)),
)
VT = SIMPLE.thermal


def turned(device):
    """Return the same device after a change of x and y."""
    return tcad.Device(
        device.y,
        device.x,
        [tcad.Box(box.y, box.x, box.permittivity) for box in device.boxes],
        [tcad.Doping(one.density, one.y, one.x, one.spread) for one in device.doping],
        {name: tcad.Contact(c.y, c.x, c.work_function) for name, c in device.contacts.items()},
        device.silicon,
    )


def diode(acceptors, donors, side=1000.0):
    """Return a diode of 100 nm by twice the side."""
    return tcad.Device(
        x=[0, 100],
        y=tcad.lines([0, side, 2 * side], {side: 1, 0: 20, 2 * side: 20}),
        boxes=[tcad.Box((0, 100), (0, 2 * side))],
        doping=[tcad.Doping(-acceptors, y=(0, side)), tcad.Doping(donors, y=(side, 2 * side))],
        contacts={"p": tcad.Contact((0, 100), 0), "n": tcad.Contact((0, 100), 2 * side)},
        silicon=SIMPLE,
    )


def test_resistance():
    bar = tcad.Device(
        x=[0, 50, 200],
        y=np.linspace(0, 1000, 8),
        boxes=[tcad.Box((0, 200), (0, 1000))],
        doping=[tcad.Doping(1e17)],
        contacts={"top": tcad.Contact((0, 200), 0), "bottom": tcad.Contact((0, 200), 1000)},
        silicon=SIMPLE,
    )
    current = tcad.solve(bar, top=0.1).current
    # Ohm: 0.2 um by 1 um, and a length of 1 um.
    assert current["top"] == pytest.approx(CHARGE * 1e17 * 1000 * 0.1 * 0.2e-4, rel=1e-9)
    assert current["bottom"] == pytest.approx(-current["top"], rel=1e-9)


@pytest.mark.parametrize("change", [lambda device: device, turned])
def test_diode(change):
    acceptors, donors = 1e17, 5e16
    device = change(diode(acceptors, donors))
    volts = np.array([0.2, 0.3, 0.4, 0.5])
    found = tcad.sweep(device, p=volts).current["p"]
    # Shockley: the minority carriers cross the part of each side without a field.
    square = float(SIMPLE.intrinsic(0)) ** 2
    barrier = VT * np.log(acceptors * donors / square) - volts - 2 * VT
    width = np.sqrt(2 * 11.7 * VACUUM / CHARGE * barrier * (1 / acceptors + 1 / donors))
    left = 1e-4 - width * donors / (acceptors + donors)
    right = 1e-4 - width * acceptors / (acceptors + donors)
    flow = 1000 / acceptors / left + 400 / donors / right
    known = CHARGE * VT * square * flow * np.expm1(volts / VT) * 0.1e-4 * 1e-4
    # The edge of the junction is not sharp, but it is some nm in 1000.
    np.testing.assert_allclose(found, known, rtol=2e-3)


def test_barrier_of_a_junction():
    device = diode(1e17, 5e16)
    state = tcad.solve(device)
    barrier = state.potential[-1, 0] - state.potential[0, 0]
    known = VT * np.log(1e17 * 5e16 / float(SIMPLE.intrinsic(0)) ** 2)
    assert barrier == pytest.approx(known, rel=1e-9)
    assert state.current["p"] == pytest.approx(0, abs=1e-19)  # rounding
    np.testing.assert_allclose(state.electrons * state.holes, SIMPLE.intrinsic(0) ** 2, rtol=1e-6)


@pytest.mark.parametrize("gate", [-1.5, 0.3, 1.0, 2.5])
def test_capacitor(gate):
    doping, oxide = 1e17, 5.0
    device = tcad.Device(
        x=[0, 10],
        y=np.concatenate([[-oxide], tcad.lines([0, 600], {0: 0.02}, growth=0.03)]),
        boxes=[tcad.Box((0, 10), (0, 600)), tcad.Box((0, 10), (-oxide, 0), 3.9)],
        doping=[tcad.Doping(-doping)],
        contacts={
            "gate": tcad.Contact((0, 10), -oxide, 4.5),
            "bulk": tcad.Contact((0, 10), 600),
        },
        silicon=SIMPLE,
    )
    potential = tcad.solve(device, gate=gate).potential[:, 0]
    metal, surface, deep = potential[0], potential[1], potential[-1]
    # First integral of the equation of Poisson, from the bulk to the surface.
    bend = (surface - deep) / VT
    ratio = (float(SIMPLE.intrinsic(0)) / doping) ** 2
    square = np.exp(-bend) + bend - 1 + ratio * (np.exp(bend) - bend - 1)
    field = np.sign(bend) * np.sqrt(2 * CHARGE * doping * VT * square / (11.7 * VACUUM))
    assert 3.9 * (metal - surface) / (oxide * 1e-7) == pytest.approx(11.7 * field, rel=1e-3)


@pytest.mark.parametrize("temperature", [250.0, 300.0, 400.0])
def test_swing_of_a_thin_transistor(temperature):
    # With a gate at each side of a thin layer without doping, the gates move all the barrier.
    silicon = tcad.Silicon(temperature=temperature, narrowing=False)
    length, side, layer, oxide = 200, 40, 10, 2
    end = 2 * side + length
    below = tcad.lines([0, layer / 2, layer], {0: 0.5, layer: 0.5})
    device = tcad.Device(
        x=tcad.lines([0, side, side + length, end], {side: 2, side + length: 2}),
        y=np.concatenate([[-oxide, -oxide / 2], below, [layer + oxide / 2, layer + oxide]]),
        boxes=[
            tcad.Box((0, end), (0, layer)),
            tcad.Box((side, side + length), (-oxide, 0), 3.9),
            tcad.Box((side, side + length), (layer, layer + oxide), 3.9),
        ],
        doping=[tcad.Doping(1e20, (0, side)), tcad.Doping(1e20, (side + length, end))],
        contacts={
            "gate": tcad.Contact((side, side + length), -oxide, 4.6),
            "back": tcad.Contact((side, side + length), layer + oxide, 4.6),
            "source": tcad.Contact(0, (0, layer)),
            "drain": tcad.Contact(end, (0, layer)),
        },
        silicon=silicon,
    )
    volts = np.array([0.0, 0.05, 0.1])
    curve = tcad.sweep(device, gate=volts, back=volts, drain=0.05)
    known = np.log(10) * silicon.thermal
    assert tcad.swing(volts, curve.current["drain"]) == pytest.approx(known, rel=5e-3)
