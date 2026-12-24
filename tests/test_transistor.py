"""Behaviour of the transistor and of the solver."""

import numpy as np
import pytest

import opentcad as tcad
from opentcad._system import Inside, Past, System


@pytest.fixture(scope="module")
def curves():
    device = tcad.mosfet(mesh=2)
    volts = np.linspace(-0.2, 1.2, 8)
    return {drain: tcad.sweep(device, gate=volts, drain=drain) for drain in (0.05, 1.0)}


def test_transistor_turns_on(curves):
    current = curves[0.05].current["drain"]
    assert np.all(np.diff(current) > 0)
    assert current[-1] > 1e5 * current[0]
    assert np.all(curves[1.0].current["drain"] > current)


def test_no_current_is_lost(curves):
    for curve in curves.values():
        total = sum(curve.current.values())
        assert np.all(np.abs(total) < 1e-6 * curve.current["drain"])
        assert np.all(curve.current["gate"] == 0)


def test_grid(curves):
    fine = tcad.sweep(tcad.mosfet(mesh=1), gate=[1.2], drain=0.05).current["drain"][0]
    assert curves[0.05].current["drain"][-1] == pytest.approx(fine, rel=0.08)


def test_short_transistor_is_harder_to_turn_off():
    leaks = [
        tcad.sweep(tcad.mosfet(length=length, mesh=2), gate=[0], drain=1).current["drain"][0]
        for length in (250, 120, 60)
    ]
    assert leaks[1] > 10 * leaks[0]
    assert leaks[2] > 10 * leaks[1]


def test_electrons_and_holes_are_symmetric():
    silicon = tcad.Silicon(
        lifetimes=(1e-7, 1e-7),
        mobility=tcad.Mobility(surface=False, saturation=False, constant=(300, 300)),
    )
    currents = []
    for kind, sign in (("n", 1), ("p", -1)):
        work = silicon.middle - sign * 0.5
        device = tcad.mosfet(length=100, work_function=work, kind=kind, silicon=silicon, mesh=2)
        curve = tcad.sweep(device, gate=[0, sign * 1.0], drain=sign * 0.5)
        currents.append(sign * curve.current["drain"])
    np.testing.assert_allclose(currents[0], currents[1], rtol=1e-6)


def test_order_of_the_source_and_the_drain():
    device = tcad.mosfet(length=100, mesh=2)
    one = tcad.solve(device, gate=0.8, drain=0.6).current
    two = tcad.solve(device, gate=0.8, source=0.6).current
    assert one["drain"] == pytest.approx(two["source"], rel=1e-6)


def test_spread_makes_the_channel_shorter():
    sharp, wide = (
        tcad.solve(tcad.mosfet(length=120, spread=spread, mesh=2), gate=1, drain=0.05)
        for spread in (0, 20)
    )
    assert wide.current["drain"] > 1.05 * sharp.current["drain"]


@pytest.mark.parametrize("rate", [0, 1e12])
@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize(
    "silicon", [None, tcad.Silicon(mobility=tcad.Mobility(constant=(500, 200)))]
)
def test_derivatives(silicon, frozen, rate):
    if frozen:  # in this mode the mobility has no derivative, so it has to be constant
        flat = tcad.Mobility(surface=False, saturation=False, constant=(500, 200))
        silicon = tcad.Silicon(mobility=flat)
    device = tcad.mosfet(length=60, silicon=silicon, mesh=4)
    system = System(device)
    state = tcad.solve(device, gate=0.7, drain=0.4)
    point = [np.nan_to_num(state.potential.ravel())]
    point += [np.where(system.inside, n.ravel(), 1) for n in (state.electrons, state.holes)]
    generator = np.random.default_rng(1)
    move = [generator.normal(size=system.size) * system.used * 0.01 * system.thermal]
    move += [generator.normal(size=system.size) * system.inside * 0.01 * n for n in point[1:]]
    for name, nodes in system.contacts.items():
        for part in move[: 1 if name in system.gates else 3]:
            part[nodes] = 0
    past = Past(rate)
    _, slopes, _ = system.equations(Inside(*point), frozen, past)
    values = np.bincount(system.target, slopes[system.kept], len(system.row))
    change = values * np.concatenate(move)[system.free][system.column]
    expected = np.bincount(system.row, change, len(system.free))
    small = 1e-4
    ends = [
        system.equations(
            Inside(*(one + sign * small * part for one, part in zip(point, move, strict=True))),
            frozen,
            past,
        )[0]
        for sign in (1, -1)
    ]
    found = ((ends[0] - ends[1]) / (2 * small))[system.free]
    kind = system.free // system.size
    for one in range(3):
        chosen = kind == one
        error = np.linalg.norm((found - expected)[chosen]) / np.linalg.norm(expected[chosen])
        assert error < 1e-6


def test_state_has_the_shape_of_the_grid():
    device = tcad.mosfet(mesh=3)
    state = tcad.solve(device, gate=1.0)
    assert state.potential.shape == state.electrons.shape == device.shape
    sideways, down = state.field
    assert sideways.shape == down.shape == (device.shape[0] - 1, device.shape[1] - 1)
    above = device.y < 0
    assert np.all(state.electrons[above] == 0)
    assert np.isnan(state.potential[0, 0])  # there is nothing over the source
    assert state.voltage == {"gate": 1.0, "source": 0.0, "drain": 0.0, "bulk": 0.0}


def test_large_steps_become_smaller():
    device = tcad.mosfet(length=60, mesh=3)
    one = tcad.solve(device, gate=1.2, drain=1.2, step=5).current["drain"]
    two = tcad.solve(device, gate=1.2, drain=1.2, step=0.1).current["drain"]
    assert one == pytest.approx(two, rel=1e-6)


def test_no_solution():
    def broken(carrier, along, across, doping, depth, temperature):
        return np.full(doping.shape, np.nan)

    device = tcad.mosfet(mesh=4, silicon=tcad.Silicon(mobility=broken))
    with pytest.raises(tcad.ConvergenceError, match="no solution near"):
        tcad.solve(device, drain=0.1)
