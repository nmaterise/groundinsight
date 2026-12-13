# explorations/lab_rack/test_rack_model.py
# ruff: noqa: D103  -- test names state what they check
"""
Checks of the rack model against closed forms and the groundinsight solver.

Run with ``poetry run pytest explorations/lab_rack -q``.
"""

import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[2]))  # repository root, for tests._reference_mna
import rack_model as rm  # noqa: E402  (exploration module, not a package)

F = 50.0


def _square(side=1.0, r_side=0.1, earth=True):
    """A square loop in the xy plane, one conductor per side."""
    corners = [(0, 0, 0), (side, 0, 0), (side, side, 0), (0, side, 0)]
    nodes = {f"n{i}": rm.Node(f"n{i}", p) for i, p in enumerate(corners)}
    if earth:
        nodes["n0"].earth_ohm = 1.0
    cond = [
        rm.Conductor(f"s{i}", f"n{i}", f"n{(i + 1) % 4}", r_side / side, 0.001, "bond")
        for i in range(4)
    ]
    return rm.Rack(nodes, cond)


def test_uniform_field_loop_current_is_faraday_over_r():
    rack = _square()
    b = 1e-6
    sol = rm.solve(rack, F, [rm.UniformField((0, 0, b))], with_inductance=False)
    emf = -1j * 2 * math.pi * F * b * 1.0  # counter-clockwise path, flux +z
    assert sol.current[0] == pytest.approx(emf / 0.4, rel=1e-9)
    assert np.allclose(sol.current, sol.current[0])


def test_currents_do_not_depend_on_the_gauge():
    rack = _square()
    one = rm.solve(rack, 1e3, [rm.UniformField((1e-6, 2e-6, 3e-6))])
    two = rm.solve(rack, 1e3, [rm.UniformField((1e-6, 2e-6, 3e-6), origin=(5.0, -3.0, 2.0))])
    assert np.allclose(one.current, two.current, rtol=1e-9, atol=1e-15)
    assert not np.allclose(one.u, two.u)


def test_line_current_flux_matches_closed_form():
    # long wire along y at x = -d; square loop from x=0..1: Phi = mu0 I h/(2pi) ln((d+1)/d)
    rack = _square()
    d, i_line = 0.5, 10.0
    sol = rm.solve(rack, F, [rm.LineCurrent((-d, 0, 0), (0, 1, 0), i_line)], with_inductance=False)
    phi = rm.MU0 * i_line * 1.0 / (2 * math.pi) * math.log((d + 1.0) / d)
    # field of a +y current at x > its position points -z: clockwise flux
    assert abs(sol.current[0]) == pytest.approx(2 * math.pi * F * phi / 0.4, rel=1e-6)


def test_square_loop_inductance_close_to_grover():
    # Loop inductance from the partial-inductance matrix against the closed
    # form for a square of side s and wire radius a (Grover):
    # L = 2 mu0 s / pi * (ln(s/a) - 0.774)  (+ internal mu0 s / (2 pi) at DC)
    rack = _square()
    lp = rm.partial_inductance(rack)
    loop = float(np.sum(lp))  # all four sides in series, same orientation
    s, a = 1.0, 0.001
    grover = 2 * rm.MU0 * s / math.pi * (math.log(s / a) - 0.774) + rm.MU0 * s / (2 * math.pi)
    assert loop == pytest.approx(grover, rel=0.03)


def test_conductive_injection_matches_groundinsight():
    gi = pytest.importorskip("groundinsight")
    rack = rm.qblox_rack()
    # groundinsight: a source at QBX_DC1 with the fault at WALL_PE extracts
    # the current there; in our frame, inject +1 A at QBX_DC1 and -1 A at
    # WALL_PE (whose shunt then carries nothing extra).
    ours = rm.solve(rack, F, injections={"QBX_DC1": 1.0, "WALL_PE": -1.0}, with_inductance=False)
    net = rm.to_groundinsight(rack, [F])
    gi.create_source(name="leak", bus="QBX_DC1", values={F: 1.0}, network=net)
    gi.create_fault(name="ret", bus="WALL_PE", network=net)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Z_E undefined etc.: not the subject here
        gi.run_fault(net, "ret")
    theirs = {r.name: complex(r.i_s_freq[F].real, r.i_s_freq[F].imag)
              for r in net.results["ret"].branches}
    for c, current in zip(rack.conductors, ours.current, strict=True):
        # package: i_s from_bus -> to_bus; its injection frame is the reverse
        assert abs(current) == pytest.approx(abs(theirs[c.name]), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("chassis", ["QBX_DC1", "SERVER"])
def test_mains_fault_matches_fully_coupled_model(chassis):
    # Second method: the oracle of the package's test suite solves line
    # conductors, PE, shields and electrodes simultaneously with the EMF as
    # excitation, in the physical frame. Z_pp of the mains cords is rebuilt
    # from the evaluated tables (Z_red + Z_m^2/Z_s); shields have no line.
    gi = pytest.importorskip("groundinsight")
    from tests import _reference_mna as ref

    rack = rm.qblox_rack()
    supply = rm.MainsSupply()
    fault = rm.mains_fault(rack, chassis, supply)
    net = rm.to_groundinsight(rack, [F], supply)
    gi.create_fault(name="mains_fault", bus=chassis, network=net)
    gi.create_voltage_source(name="db", bus="DB", voltage={F: supply.u0_v},
                             source_impedance={F: supply.z_ext_ohm}, network=net)
    data = ref.reference_network(net, F, "mains_fault")

    def c(table):
        return complex(table[F].real, table[F].imag)

    for name, br in net.branches.items():
        if br.phase_impedance is None or not np.isfinite(c(br.phase_impedance)):
            data["branches"][name]["zpp"] = complex(np.inf, 0)
        else:
            zs, zm = c(br.self_impedance), c(br.mutual_impedance)
            data["branches"][name]["zpp"] = c(br.phase_impedance) + zm * zm / zs
    sol = ref.solve_coupled(data)
    assert fault.i_fault_a == pytest.approx(abs(sol["I_F"]), rel=1e-9)
    for bus in ("RACK", "FRIDGE", chassis):
        assert fault.u_v[bus] == pytest.approx(sol["u"][bus], rel=1e-9)
    for name, per_cable in fault.shield_a.items():
        count = next(x.count for x in rack.conductors if x.name == name)
        assert per_cable == pytest.approx(abs(sol["I_s"][name]) / count, rel=1e-8, abs=1e-9)


def test_drawings_show_every_conductor():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    rack = rm.qblox_rack()
    supply = rm.MainsSupply()
    try:
        ax = rack.draw_grounding_circuit()
        edges = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
        assert len(edges) == len(rack.conductors)
        fault = rm.mains_fault(rack, "QBX_DC1", supply)
        ax = rack.draw_grounding_circuit(currents=fault.currents(), supply=supply)
        edges = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
        assert len(edges) == len(rack.conductors) + 1  # and the feeder
        ax = rack.draw_lab_layout(supply=supply, fields=[rm.UniformField((0, 1e-6, 0))])
        # one polyline per conductor, each through all its route points
        routes = [line for line in ax.lines if len(line.get_data_3d()[0]) >= 2]
        assert len(routes) >= len(rack.conductors)
        ax = rack.draw_lab_layout(region="rack")
        lo, hi = np.array(rm.RACK_BOX[0]), np.array(rm.RACK_BOX[1])
        for line in ax.lines[: len(rack.conductors)]:
            pts = np.array(line.get_data_3d()).T
            assert np.all(pts >= lo - 1e-9) and np.all(pts <= hi + 1e-9)
        with pytest.raises(ValueError, match="region"):
            rack.draw_lab_layout(region="lab")
    finally:
        plt.close("all")


def test_routes_follow_the_frame():
    # no bond or cord crosses the cabinet diagonally: every segment of the
    # rack-internal PE cords and ear bonds is parallel to an axis
    rack = rm.qblox_rack()
    for c in rack.conductors:
        if c.name.endswith(("_ears", "_pe")) and c.name.startswith(("QBX", "SERVER", "SWITCH", "CDU")):
            seg = np.diff(rack.route(c), axis=0)
            moving = np.count_nonzero(np.abs(seg) > 1e-9, axis=1)
            assert np.all(moving[1:] <= 1), c.name  # first leg leaves the chassis
