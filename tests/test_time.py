"""Small signals, voltages that change in time, and circuits."""

import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.special import erfinv

import opentcad as tcad
from opentcad._system import System
from opentcad.physics import CHARGE, VACUUM

NMOS = tcad.mosfet(work_function=4.3, mesh=5)
PMOS = tcad.mosfet(work_function=5.0, kind="p", mesh=5)
BASE = 1e17  # doping of the side of the diode with little doping, in 1/cm3


def constant(carrier, along, across, doping, depth, temperature):
    return (1000.0, 400.0)[carrier] + 0 * along


@pytest.fixture(scope="module")
def diode():
    """A long diode: its lifetime, its diffusion length in nm, and the device."""
    silicon = tcad.Silicon(lifetimes=(1.1e-2, 1.1e-2), mobility=constant, narrowing=False)
    lifetime = float(silicon.lifetime(1, np.array([BASE]))[0])
    long = np.sqrt(400 * silicon.thermal * lifetime) * 1e7
    end = 2e4 + 4 * long
    y = tcad.lines([0, 2e4, end], {0: 50, 2e4: 2, end: 6e4}, 0.12)
    wide = (0, 1000)
    device = tcad.Device(
        x=[0, 1000],
        y=y,
        boxes=[tcad.Box(wide, (0, end))],
        doping=[tcad.Doping(-1e21, y=(0, 2e4)), tcad.Doping(BASE, y=(2e4, end))],
        contacts={"p": tcad.Contact(wide, 0), "n": tcad.Contact(wide, end)},
        silicon=silicon,
    )
    return lifetime, long, device


def inverter(load=2e-15):
    circuit = tcad.Circuit()
    circuit.add(NMOS, gate="input", drain="output")
    circuit.add(PMOS, width=2, gate="input", drain="output", source="supply", bulk="supply")
    circuit.capacitor("output", "ground", load)
    return circuit


def test_diode_with_a_small_wave(diode):
    # The holes diffuse with a length that depends on the frequency: Y = G sqrt(1 + i w t).
    lifetime, long, device = diode
    state = tcad.solve(device, p=0.72)
    ohms = 4 * long * 1e-7 / (CHARGE * 1000 * BASE) / 1e-8
    exact = []
    found = []
    for turns in (1e-3, 0.1, 1, 10):
        small = tcad.small_signal(state, turns / lifetime / (2 * np.pi))
        found.append(1 / (1 / complex(small.matrix[1, 1]) - ohms))
        exact.append(np.sqrt(1 + 1j * turns))
    np.testing.assert_allclose(np.array(found) / found[0].real, exact, rtol=0.01)


@pytest.mark.parametrize("ratio", [1.0, 3.0])
def test_diode_that_turns_off(diode, ratio):
    # Kingston (1954): erf(sqrt(t / lifetime)) = forward / (forward + reverse).
    lifetime, _, device = diode
    current = tcad.solve(device, p=0.72).current["p"]
    circuit = tcad.Circuit()
    circuit.add(device, n="cathode")
    circuit.resistor("source", "cathode", 100 / current)
    wave = ([1e-6 * lifetime, 2e-6 * lifetime], [-100.72, 100 * ratio - 0.72])
    signal = tcad.transient(circuit, 0.3 * lifetime, source=wave)
    volts = signal.voltage["cathode"]
    last = np.flatnonzero(volts < -0.57)[-1]
    end = np.interp(-0.57, volts[last : last + 2], signal.time[last : last + 2])
    assert end / lifetime == pytest.approx(erfinv(1 / (1 + ratio)) ** 2, rel=0.03)


def test_resistor_and_capacitor():
    # A piece of silicon with a doping of 1e18 is the resistor.
    silicon = tcad.Silicon(mobility=constant)
    bar = tcad.Device(
        np.linspace(0, 1000, 11),
        [0, 100],
        [tcad.Box((0, 1000), (0, 100))],
        [tcad.Doping(1e18)],
        {"left": tcad.Contact(0, (0, 100)), "right": tcad.Contact(1000, (0, 100))},
        silicon,
    )
    ohms = 1000 / 100 / (CHARGE * 1000 * 1e18) / 1e-4
    circuit = tcad.Circuit()
    circuit.add(bar, width=2, left="source", right="output")
    circuit.capacitor("output", "ground", 1e-12)
    constant_time = ohms / 2 * 1e-12
    wave = ([0, 1e-3 * constant_time], [0, 0.1])
    signal = tcad.transient(circuit, 4 * constant_time, source=wave, tolerance=1e-5)
    after = signal.time > 0.1 * constant_time
    turns = signal.time[after] / constant_time - 5e-4
    np.testing.assert_allclose(
        signal.voltage["output"][after], 0.1 * (1 - np.exp(-turns)), atol=1e-4
    )


def test_gate_capacitance():
    # With many electrons below the gate, it is close to the one of the oxide.
    small = tcad.small_signal(tcad.solve(tcad.mosfet(mesh=2), gate=3), 1e3)
    oxide = 3.9 * VACUUM * 180 / 3.5 * 1e-4
    assert 0.9 * oxide < small.capacitance("gate", "gate") < 1.15 * oxide


def test_small_signal_is_the_slope():
    state = tcad.solve(NMOS, gate=0.8, drain=1)
    small = tcad.small_signal(state, 1e3)
    curve = tcad.sweep(NMOS, gate=[0.7999, 0.8001], drain=1)
    slope = np.diff(curve.current["drain"])[0] / 2e-4
    assert small.conductance("drain", "gate") == pytest.approx(slope, rel=1e-5)
    # The same voltage at each contact changes nothing, and no charge is lost.
    large = np.abs(small.matrix).max()
    assert np.abs(small.matrix.sum(axis=0)).max() < 1e-9 * large
    assert np.abs(small.matrix.sum(axis=1)).max() < 1e-9 * large
    with pytest.raises(ValueError, match="no contact base"):
        small.capacitance("base", "gate")
    with pytest.raises(ValueError, match="positive"):
        tcad.small_signal(state, 0)


def test_transistor_in_time():
    signal = tcad.transient(NMOS, 6e-11, gate=([1e-11, 3e-11], [0, 1.2]), drain=1)
    total = np.sum(list(signal.current.values()), axis=0)
    assert np.abs(total).max() < 1e-6 * signal.current["drain"].max()
    # At the end it is the constant state, and the charge of the gate is the one that entered.
    last = tcad.solve(NMOS, gate=1.2, drain=1)
    assert signal.last.current["drain"] == pytest.approx(last.current["drain"], rel=1e-5)
    np.testing.assert_allclose(signal.last.potential, last.potential, atol=1e-4)
    system = System(NMOS)
    charges = [
        CHARGE * 1e-4 * -(system.laplace @ np.nan_to_num(state.potential.ravel()))
        for state in (tcad.solve(NMOS, drain=1), last)
    ]
    found = trapezoid(signal.current["gate"], signal.time)
    gate = system.contacts["gate"]
    assert found == pytest.approx((charges[1] - charges[0])[gate].sum(), rel=0.01)


def test_inverter():
    volts = np.linspace(0, 1.2, 9)
    curve = tcad.sweep(inverter(), input=volts, supply=1.2)
    output = curve.voltage["output"]
    assert np.all(np.diff(output) < 0)
    assert output[0] > 1.199
    assert output[-1] < 0.001
    # The same current goes through both transistors.
    np.testing.assert_allclose(curve.current["supply"], -curve.current["ground"], rtol=1e-3)
    assert len(curve.states) == 2


def test_inverter_in_time():
    wave = ([5e-12, 15e-12], [0, 1.2])
    slow, fast = (
        tcad.transient(inverter(load), 5e-11, input=wave, supply=1.2) for load in (3e-15, 1e-15)
    )
    times = [np.interp(-0.6, -one.voltage["output"], one.time) for one in (slow, fast)]
    assert 10e-12 < times[1] < times[0] < 5e-11
    assert slow.voltage["output"][-1] < 0.05
    assert slow.voltage["output"].max() > 1.21  # the gate pushes the output up at the beginning


def test_start():
    # Two inverters that look at each other keep what they had at the beginning.
    memory = tcad.Circuit()
    for one, two in (("a", "b"), ("b", "a")):
        memory.add(NMOS, gate=one, drain=two)
        memory.add(PMOS, width=2, gate=one, drain=two, source="supply", bulk="supply")
    signal = tcad.transient(memory, 1e-10, supply=1.2, start={"a": 0.7, "b": 0.5})
    assert signal.voltage["a"][-1] > 1.15
    assert signal.voltage["b"][-1] < 0.05
    with pytest.raises(ValueError, match="not a free node"):
        tcad.transient(memory, 1e-10, supply=1.2, start={"supply": 1})


def test_function_of_the_time():
    turns = 2 * np.pi * 1e10
    signal = tcad.transient(NMOS, 3e-11, gate=lambda time: np.sin(turns * time), drain=0.5)
    np.testing.assert_allclose(signal.voltage["gate"], np.sin(turns * signal.time))


@pytest.mark.parametrize(
    ("change", "text"),
    [
        ({"until": 0}, "positive"),
        ({"tolerance": 0}, "positive"),
        ({"gate": ([0, 1], [0])}, "pair of lists"),
        ({"gate": ([1, 0], [0, 1])}, "pair of lists"),
        ({"gate": np.nan}, "pair of lists"),
        ({"base": 1}, "no contact base"),
    ],
)
def test_wrong_waves(change, text):
    with pytest.raises(ValueError, match=text):
        tcad.transient(NMOS, **{"until": 1e-11, **change})


def test_wrong_circuits():
    circuit = tcad.Circuit()
    with pytest.raises(ValueError, match="no devices"):
        tcad.sweep(circuit)
    for call in (
        lambda: circuit.add(NMOS, width=0),
        lambda: circuit.resistor("a", "b", 0),
        lambda: circuit.capacitor("a", "b", -1),
    ):
        with pytest.raises(ValueError, match="positive"):
            call()
    with pytest.raises(ValueError, match="no contact base"):
        circuit.add(NMOS, base="a")
    circuit.add(NMOS, gate="a", drain="b")
    with pytest.raises(ValueError, match="node a has no path"):
        tcad.sweep(circuit, b=1)
    with pytest.raises(ValueError, match="no node c"):
        tcad.sweep(circuit, a=1, b=1, c=1)
    with pytest.raises(ValueError, match="no node ground"):
        tcad.sweep(circuit, a=1, b=1, ground=1)
