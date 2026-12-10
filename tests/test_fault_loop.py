# tests/test_fault_loop.py
"""
The low-voltage fault loop (``solve_fault_loop``) against an independent model.

The package closes the loop by one unit-current solve and Kirchhoff's voltage
law (Tellegen sum over the phase currents). The oracle,
:func:`tests._reference_mna.solve_coupled`, solves phase conductors, PE
conductors and electrodes of the same installation simultaneously with the
EMF as its excitation, in the physical sign frame. Its phase-earth impedance
``Z_pp`` is taken from a numeric Carson evaluation of the construction data
(``_carson``), not from the package's ``phase_impedance``, so the symbolic
formulas of ``line_pe_cable_type`` and the reduction ``Z_red -> Z_pp`` are
checked as well. Lengths are in km, the package convention.
"""

import copy
import math

import pytest

import groundinsight as gi
from groundinsight.analysis import fault_loop as fl
from tests import _reference_mna as ref

F = 50.0
E = 230.0
Z_SRC = 0.01 + 0.04j


def _carson(area_mm2, spacing_mm, rho=100.0, f=F):
    """Per-km ``(Z_pp, Z_ss, Z_m)`` of two equal Cu cores, evaluated numerically."""
    r = 1e3 * 0.017241 / area_mm2
    gmr = 1e-3 * math.sqrt(area_mm2 / math.pi) * math.exp(-0.25)
    depth = 658 * math.sqrt(rho / f)
    earth = math.pi**2 * 1e-4 * f
    x = 4 * math.pi * 1e-4 * f
    zself = r + earth + 1j * x * math.log(depth / gmr)
    zm = earth + 1j * x * math.log(depth / (1e-3 * spacing_mm))
    return zself, zself, zm


def _cable(name, area_mm2, spacing_mm, grounding_conductor=True):
    """``(type, Z_pp per km)``; without a PE the type has a line conductor only."""
    zpp, _, _ = _carson(area_mm2, spacing_mm)
    if not grounding_conductor:
        return (
            gi.BranchType(
                name=name, grounding_conductor=False,
                self_impedance_formula="nan", mutual_impedance_formula="0",
                phase_impedance_formula=f"({zpp.real!r}+{zpp.imag!r}*j)*l",
            ),
            zpp,
        )
    return gi.line_pe_cable_type(name, area_mm2, spacing_mm=spacing_mm), zpp


def _bus(net, name, r):
    gi.create_bus(
        name=name, network=net,
        type=gi.BusType(name=name, system_type="LV", voltage_level=0.4,
                        impedance_formula=f"{r} + 0*rho"),
    )


def _network(spec, buses, fault_bus, frequencies=(F,)):
    """``spec``: list of (name, from, to, length, (type, zpp_per_m))."""
    net = gi.create_network(name="lv", frequencies=list(frequencies))
    for name, r in buses.items():
        _bus(net, name, r)
    zpp = {}
    for name, a, b, length, (btype, zpp_m) in spec:
        gi.create_branch(name=name, type=btype, from_bus=a, to_bus=b, length=length, network=net)
        zpp[name] = zpp_m * length
    gi.create_fault(name="pe_fault", bus=fault_bus, network=net)
    return net, zpp


def _oracle(net, zpp, supply_bus):
    work = copy.deepcopy(net)
    gi.create_voltage_source(
        name="tr", bus=supply_bus, voltage={F: E}, source_impedance={F: Z_SRC}, network=work
    )
    data = ref.reference_network(work, F, "pe_fault")
    for name, value in zpp.items():
        data["branches"][name]["zpp"] = value
    return ref.solve_coupled(data)


def _tn_s():
    sup = _cable("NYY_25", 25.0, 12.0)
    fin = _cable("NYM_2.5", 2.5, 5.0)
    spec = [("k_sup", "TR", "DB", 0.080, sup), ("k_fin", "AP", "DB", 0.030, fin)]
    return _network(spec, {"TR": 2.0, "DB": 30.0, "AP": 200.0}, "AP")


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(_tn_s, id="TN-S radial, branch against the flow"),
        pytest.param(
            lambda: _network(
                [
                    ("k_sup", "TR", "DB", 0.080, _cable("L+N", 25.0, 12.0, False)),
                    ("k_fin", "DB", "AP", 0.030, _cable("NYM_2.5", 2.5, 5.0)),
                ],
                {"TR": 2.0, "DB": 30.0, "AP": 200.0},
                "AP",
            ),
            id="TT: no PE between transformer and installation",
        ),
        pytest.param(
            lambda: _network(
                [
                    ("a1", "TR", "A", 0.050, _cable("C", 10.0, 8.0)),
                    ("a2", "A", "F", 0.020, _cable("C", 10.0, 8.0)),
                    ("b1", "TR", "B", 0.040, _cable("C", 10.0, 8.0)),
                    ("b2", "F", "B", 0.060, _cable("C", 10.0, 8.0)),
                ],
                {"TR": 2.0, "A": 50.0, "B": 50.0, "F": 100.0},
                "F",
            ),
            id="ring of one construction (uniform Zm/Zs)",
        ),
    ],
)
def test_loop_matches_fully_coupled_model(build):
    net, zpp = build()
    supply = "TR"
    loop = gi.solve_fault_loop(net, "pe_fault", supply, u0=E, z_src=Z_SRC)
    sol = _oracle(net, zpp, supply)
    fault_bus = net.faults["pe_fault"].bus
    assert loop.i_fault[F] == pytest.approx(sol["I_F"], rel=1e-9)
    assert loop.epr_fault_bus[F] == pytest.approx(sol["u"][fault_bus], rel=1e-9)
    # every PE current of the scaled solve, physical frame on both sides
    for row in loop.result.branches:
        value = complex(row.i_s_freq[F].real, row.i_s_freq[F].imag)
        assert value == pytest.approx(sol["I_s"][row.name], rel=1e-9, abs=1e-9)


def test_tt_current_is_set_by_the_electrodes():
    # Resistive closed form: no metallic return to the star point, so the
    # loop is Z_src, both line conductors, the appliance electrode in parallel
    # with (PE + board electrode), and the transformer electrode R_B.
    net, _ = _network(
        [
            ("k_sup", "TR", "DB", 0.080, _cable("L+N", 25.0, 12.0, False)),
            ("k_fin", "DB", "AP", 0.030, _cable("NYM_2.5", 2.5, 5.0)),
        ],
        {"TR": 2.0, "DB": 30.0, "AP": 200.0},
        "AP",
    )
    loop = gi.solve_fault_loop(net, "pe_fault", "TR", u0=E, z_src=Z_SRC)
    r_cu = 1.72e-8
    r_sup, r_fin = r_cu / 25e-6 * 80.0, r_cu / 2.5e-6 * 30.0  # metres
    earth = 1.0 / (1.0 / 200.0 + 1.0 / (r_fin + 30.0))
    closed_form = E / (Z_SRC.real + r_sup + r_fin + earth + 2.0)
    assert abs(loop.i_fault[F]) == pytest.approx(closed_form, rel=0.01)


def test_example_loop_numbers_and_input_untouched():
    net, _ = _tn_s()
    gi.create_source(name="mv_infeed", bus="TR", values={F: 1000.0}, network=net)
    before = net.model_dump_json()
    loop = gi.solve_fault_loop(net, "pe_fault", "TR", u0=E, z_src=Z_SRC)
    assert net.model_dump_json() == before
    assert net.results == {}
    assert list(loop.network.sources) == [fl.SUPPLY_SOURCE_NAME]
    assert abs(loop.i_fault[F]) == pytest.approx(427.8424351065, rel=1e-9)
    # Z_s against a hand sum of the metallic loop: line + PE of both cables
    # plus Z_src, with the earth path in parallel a little lower.
    metallic = Z_SRC
    for area, spacing, length in ((25.0, 12.0, 0.080), (2.5, 5.0, 0.030)):
        zpp, zss, zm = _carson(area, spacing)
        metallic += (zpp + zss - 2 * zm) * length
    assert abs(loop.z_loop[F]) < abs(metallic)
    assert abs(loop.z_loop[F]) == pytest.approx(abs(metallic), rel=0.02)


def test_existing_thevenin_source_differs_on_the_same_loop():
    # The motivation of the module: the Thevenin source leaves out the phase
    # drop and drives the coupling with E / Z_src.
    net, _ = _tn_s()
    loop = gi.solve_fault_loop(net, "pe_fault", "TR", u0=E, z_src=Z_SRC)
    gi.create_voltage_source(name="tr", bus="TR", voltage={F: E}, source_impedance={F: Z_SRC}, network=net)
    with pytest.warns(gi.ModelAssumptionWarning, match="Thevenin"):
        gi.run_fault(net, "pe_fault")
    epr = next(b.uepr for b in net.results["pe_fault"].buses if b.name == "AP")
    assert epr == pytest.approx(203.68, abs=0.01)
    assert abs(loop.epr_fault_bus[F]) == pytest.approx(109.55, abs=0.01)


def test_several_frequencies_need_a_table():
    sup = _cable("NYY_25", 25.0, 12.0)
    net, _ = _network([("k", "TR", "AP", 0.050, sup)], {"TR": 2.0, "AP": 50.0}, "AP", (50.0, 250.0))
    with pytest.raises(ValueError, match="single number"):
        gi.solve_fault_loop(net, "pe_fault", "TR", u0=E)
    with pytest.raises(ValueError, match="no value at"):
        gi.solve_fault_loop(net, "pe_fault", "TR", u0={50.0: E})
    loop = gi.solve_fault_loop(net, "pe_fault", "TR", u0={50.0: E, 250.0: 0.05 * E})
    assert loop.frequencies == [50.0, 250.0]
    with pytest.raises(ValueError, match="name the frequency"):
        gi.check_automatic_disconnection(loop, 100.0)
    assert gi.check_automatic_disconnection(loop, 100.0, frequency=50.0).frequency == 50.0


def test_missing_phase_impedance_is_an_error():
    btype = gi.BranchType(
        name="no_phase", grounding_conductor=True,
        self_impedance_formula="(0.7+0.6*j)*l", mutual_impedance_formula="0.5*j*l",
    )
    net, _ = _network([("k", "TR", "AP", 0.050, (btype, 0j))], {"TR": 2.0, "AP": 50.0}, "AP")
    with pytest.raises(ValueError, match="phase impedance"):
        gi.solve_fault_loop(net, "pe_fault", "TR", u0=E)


@pytest.mark.parametrize(
    "fault, supply, match",
    [("nope", "TR", "Fault 'nope'"), ("pe_fault", "XX", "Supply bus"), ("pe_fault", "AP", "is the fault bus")],
)
def test_bad_fault_or_supply(fault, supply, match):
    net, _ = _tn_s()
    with pytest.raises(ValueError, match=match):
        gi.solve_fault_loop(net, fault, supply, u0=E)


def test_disconnection_conditions_by_hand():
    net, _ = _tn_s()
    loop = gi.solve_fault_loop(net, "pe_fault", "TR", u0=E, z_src=Z_SRC)
    z_s = abs(loop.z_loop[F])
    i_f = E / z_s
    tn = gi.check_automatic_disconnection(loop, i_a=0.99 * i_f)
    assert tn.passed and tn.value == pytest.approx(0.99 * E)
    assert not gi.check_automatic_disconnection(loop, i_a=1.01 * i_f).passed
    r_a = abs(loop.epr_fault_bus[F]) / i_f
    tt = gi.check_automatic_disconnection(loop, i_a=0.03, system="TT")
    assert tt.value == pytest.approx(r_a * 0.03) and tt.limit == 50.0 and tt.passed
    # R_A * I_a above U_L fails even though the current would trip the device
    assert not gi.check_automatic_disconnection(loop, i_a=1.1 * 50.0 / r_a, system="TT").passed
    with pytest.raises(ValueError, match="positive"):
        gi.check_automatic_disconnection(loop, i_a=0.0)
    with pytest.raises(ValueError, match="'TN' or 'TT'"):
        gi.check_automatic_disconnection(loop, i_a=1.0, system="IT")
    assert math.isfinite(tn.i_fault)


def _impedances(btype, rho, f, length=1.0):
    """Evaluate ``(Z_ss, Z_m, Z_red)`` of a type through a one-branch network."""
    net = gi.create_network(name="t", frequencies=[f])
    for name in ("a", "b"):
        gi.create_bus(name=name, network=net, type=gi.BusType(
            name=name, system_type="LV", voltage_level=0.4, impedance_formula="1 + 0*rho"))
    br = gi.create_branch(name="k", type=btype, from_bus="a", to_bus="b", length=length,
                          specific_earth_resistance=rho, network=net)

    def value(table):
        return complex(table[f].real, table[f].imag)

    return value(br.self_impedance), value(br.mutual_impedance), value(br.phase_impedance)


@pytest.mark.parametrize("rho, f", [(30.0, 50.0), (100.0, 50.0), (1000.0, 1000.0)])
def test_cable_type_metallic_loop_is_the_two_wire_closed_form(rho, f):
    # Z_pp + Z_ss - 2 Z_m: the earth return cancels, leaving the two-wire loop.
    btype = gi.line_pe_cable_type("cord", 1.5, 1.0, spacing_mm=2.8)
    zss, zm, zred = _impedances(btype, rho, f)
    zpp = zred + zm * zm / zss
    gmr_l = 1e-3 * math.sqrt(1.5 / math.pi) * math.exp(-0.25)
    gmr_pe = 1e-3 * math.sqrt(1.0 / math.pi) * math.exp(-0.25)
    closed = (17.241 / 1.5 + 17.241 / 1.0
              + 1j * 4 * math.pi * 1e-4 * f * math.log(2.8e-3**2 / (gmr_l * gmr_pe)))
    assert zpp + zss - 2 * zm == pytest.approx(closed, rel=1e-9)


def test_cable_type_against_numeric_carson_and_overrides():
    zss, zm, zred = _impedances(gi.line_pe_cable_type("c", 2.5, spacing_mm=5.0), 100.0, F)
    n_pp, n_ss, n_m = _carson(2.5, 5.0)
    assert (zss, zm) == (pytest.approx(n_ss, rel=1e-12), pytest.approx(n_m, rel=1e-12))
    assert zred == pytest.approx(n_pp - n_m**2 / n_ss, rel=1e-12)
    # IEC 60228 maximum for class 1, 2.5 mm2 Cu is 7.41 Ohm/km: the override wins
    zss_max, _, _ = _impedances(
        gi.line_pe_cable_type("c", 2.5, spacing_mm=5.0, r_pe_ohm_per_km=7.41), 100.0, F)
    assert zss_max.real - zss.real == pytest.approx(7.41 - 17.241 / 2.5, rel=1e-9)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"line_mm2": 0.0, "spacing_mm": 5.0}, "line_mm2"),
        ({"line_mm2": 2.5, "spacing_mm": 1.0}, "overlap"),
        ({"line_mm2": 2.5, "spacing_mm": 5.0, "material": "Ag"}, "material"),
        ({"line_mm2": 2.5, "spacing_mm": 5.0, "r_line_ohm_per_km": -1.0}, "positive"),
    ],
)
def test_cable_type_rejects_bad_input(kwargs, match):
    with pytest.raises(ValueError, match=match):
        gi.line_pe_cable_type("c", **kwargs)
