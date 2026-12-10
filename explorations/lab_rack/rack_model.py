# explorations/lab_rack/rack_model.py
"""
Ground-loop model of an instrument rack: conductors in 3D, fields, currents.

Exploration, not package API. It answers one question: what currents flow in
the shields, PE cords and bonds of an instrument rack, and what series noise
voltage they put on the signal cables, when

* a magnetic field in the lab threads the loops those conductors form
  (uniform stray field, or the field of a long current-carrying conductor), or
* current is injected conductively into the protective-earth network
  (protective-conductor currents of switch-mode supplies, a fault elsewhere).

Model
-----
Every ground conductor (PE core of a mains cord, coax or USB shield, rack
bond, building PE run) is one *branch* between two *nodes* (chassis, PE bar,
socket), routed along a polyline in 3D. Per frequency the branches obey

    u_a - u_b = sum_c Z_bc I_c - e_b,      Z = R + j*omega*Lp,

with ``Lp`` the partial-inductance matrix of the routes (thin-wire Neumann
integrals, self terms in closed form) and ``e_b`` the EMF the field induces
along branch ``b``,

    e_b = -j*omega * integral_a^b A . dl,

``A`` being the magnetic vector potential of the field. The EMF of a single
branch depends on the gauge of ``A``; the sum around any closed loop is the
flux ``-j*omega*Phi`` and does not, so currents are gauge-invariant and node
potentials are not (tested). Nodes obey Kirchhoff's current law with optional
shunts to remote earth and current injections. Unknowns are node potentials
and branch currents (modified nodal analysis), which admits the full,
non-diagonal ``Lp`` -- something the nodal formulation of groundinsight, with
only phase-to-shield coupling, does not hold.

Limits: quasi-static (conductor lengths << wavelength; below ~10 MHz for the
few-metre runs of a rack), no capacitive coupling (isolated adapters, Y
capacitors, UTP Ethernet are open circuits), shields as single conductors
with their DC resistance as the low-frequency transfer impedance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

MU0 = 4e-7 * math.pi
RHO_CU = 1.72e-8  # Ohm*m, copper at 20 degC

Point = Tuple[float, float, float]


@dataclass
class Node:
    """A ground node: chassis, PE bar, socket, cryostat frame."""

    name: str
    pos: Point
    earth_ohm: Optional[complex] = None  # shunt to remote earth, if any


@dataclass
class Conductor:
    """A ground conductor between two nodes, routed through ``via`` points."""

    name: str
    a: str
    b: str
    r_per_m: float
    radius_m: float
    kind: str  # pe_cord | bond | coax_shield | usb_shield | stp_shield | building_pe
    via: List[Point] = field(default_factory=list)
    r_contact_ohm: float = 0.0
    count: int = 1  # identical cables in one bundle, modelled in parallel
    signal: str = ""


@dataclass
class UniformField:
    """Uniform magnetic flux density ``b_t`` (T, RMS phasor per axis)."""

    b_t: Point
    origin: Point = (0.0, 0.0, 0.0)  # gauge choice; must not change currents

    def vector_potential(self, r: np.ndarray) -> np.ndarray:
        """``A = B x (r - origin) / 2`` at the points ``r`` (n x 3)."""
        return 0.5 * np.cross(np.asarray(self.b_t, dtype=complex), r - np.asarray(self.origin))


@dataclass
class LineCurrent:
    """An infinitely long straight conductor carrying ``current_a`` (RMS)."""

    point: Point
    direction: Point
    current_a: complex
    rho0_m: float = 1.0  # gauge reference radius

    def vector_potential(self, r: np.ndarray) -> np.ndarray:
        """``A = -mu0 I / (2 pi) ln(rho / rho0) s`` along the line direction ``s``."""
        s = np.asarray(self.direction, dtype=float)
        s = s / np.linalg.norm(s)
        d = r - np.asarray(self.point)
        perp = d - np.outer(d @ s, s)
        rho = np.linalg.norm(perp, axis=1)
        mag = -MU0 * self.current_a / (2 * math.pi) * np.log(rho / self.rho0_m)
        return np.outer(mag, s)


@dataclass
class Rack:
    """Nodes and conductors of one installation."""

    nodes: Dict[str, Node]
    conductors: List[Conductor]

    def route(self, c: Conductor) -> np.ndarray:
        """The polyline of ``c`` from node ``a`` through ``via`` to node ``b``."""
        pts = [self.nodes[c.a].pos, *c.via, self.nodes[c.b].pos]
        return np.asarray(pts, dtype=float)

    def length(self, c: Conductor) -> float:
        """Routed length of ``c`` in m."""
        return float(np.sum(np.linalg.norm(np.diff(self.route(c), axis=0), axis=1)))

    def resistance(self, c: Conductor) -> float:
        """Resistance of ``c`` (bundle in parallel) including contacts, in Ohm."""
        return (c.r_per_m * self.length(c) + c.r_contact_ohm) / c.count


# --- partial inductances ----------------------------------------------------

_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)


def _segment_self(length: float, radius: float) -> float:
    """Partial self inductance of a straight round wire, low frequency (H)."""
    return MU0 * length / (2 * math.pi) * (math.log(2 * length / radius) - 0.75)


def _segment_mutual(p0, p1, q0, q1, radius: float) -> float:
    """Neumann integral of two straight segments, thin-wire reduced kernel (H)."""
    t = 0.5 * (_GL_X + 1.0)
    w = 0.5 * _GL_W
    dp, dq = p1 - p0, q1 - q0
    xs = p0 + np.outer(t, dp)
    ys = q0 + np.outer(t, dq)
    dist = np.sqrt(np.sum((xs[:, None, :] - ys[None, :, :]) ** 2, axis=2) + radius**2)
    return MU0 / (4 * math.pi) * float(dp @ dq) * float(w @ (1.0 / dist) @ w)


def partial_inductance(rack: Rack) -> np.ndarray:
    """Partial-inductance matrix of the conductors of ``rack`` (H), B x B."""
    segs = []
    for k, c in enumerate(rack.conductors):
        pts = rack.route(c)
        for i in range(len(pts) - 1):
            segs.append((k, pts[i], pts[i + 1], c.radius_m))
    n = len(rack.conductors)
    lp = np.zeros((n, n))
    for i, (ki, p0, p1, ri) in enumerate(segs):
        for j, (kj, q0, q1, rj) in enumerate(segs):
            if j < i:
                continue
            if i == j:
                value = _segment_self(float(np.linalg.norm(p1 - p0)), ri)
            else:
                value = _segment_mutual(p0, p1, q0, q1, max(ri, rj))
            lp[ki, kj] += value
            if i != j:
                lp[kj, ki] += value
    # a bundle of `count` identical cables in parallel: self term / count
    counts = np.array([c.count for c in rack.conductors], dtype=float)
    lp[np.diag_indices(n)] /= counts
    return lp


def branch_emf(rack: Rack, fields: Sequence, frequency: float) -> np.ndarray:
    """EMF ``-j omega int A.dl`` along every conductor, a -> b (V)."""
    omega = 2 * math.pi * frequency
    t = 0.5 * (_GL_X + 1.0)
    w = 0.5 * _GL_W
    emf = np.zeros(len(rack.conductors), dtype=complex)
    for k, c in enumerate(rack.conductors):
        pts = rack.route(c)
        total = 0j
        for p0, p1 in zip(pts[:-1], pts[1:], strict=True):
            xs = p0 + np.outer(t, p1 - p0)
            for f in fields:
                total += w @ (f.vector_potential(xs) @ (p1 - p0))
        emf[k] = -1j * omega * total
    return emf


# --- solve --------------------------------------------------------------------


@dataclass
class Solution:
    """Currents and potentials of one frequency, physical frame."""

    frequency: float
    node_names: List[str]
    u: np.ndarray  # node potentials, V (gauge-dependent under a field)
    current: np.ndarray  # branch currents a -> b, A (bundle total)
    rack: Rack

    def table(self) -> List[dict]:
        """One row per conductor: current per cable and series noise voltage."""
        rows = []
        for c, i in zip(self.rack.conductors, self.current, strict=True):
            per_cable = abs(i) / c.count
            noise = per_cable * c.r_per_m * self.rack.length(c) if "shield" in c.kind else None
            rows.append({
                "conductor": c.name, "kind": c.kind, "count": c.count,
                "I_per_cable_mA": 1e3 * per_cable,
                "V_series_noise_uV": None if noise is None else 1e6 * noise,
            })
        return rows


def solve(
    rack: Rack,
    frequency: float,
    fields: Sequence = (),
    injections: Optional[Dict[str, complex]] = None,
    with_inductance: bool = True,
) -> Solution:
    """
    Modified nodal analysis of ``rack`` at ``frequency``.

    ``injections`` maps node -> current injected into the node (A). At least
    one node needs ``earth_ohm`` (the reference to remote earth).
    """
    names = list(rack.nodes)
    idx = {n: i for i, n in enumerate(names)}
    n_n, n_b = len(names), len(rack.conductors)
    if not any(rack.nodes[n].earth_ohm is not None for n in names):
        raise ValueError("No node has an earth shunt; the potentials are undefined.")
    omega = 2 * math.pi * frequency
    z = np.diag([rack.resistance(c) for c in rack.conductors]).astype(complex)
    if with_inductance:
        z = z + 1j * omega * partial_inductance(rack)
    a = np.zeros((n_n + n_b, n_n + n_b), dtype=complex)
    rhs = np.zeros(n_n + n_b, dtype=complex)
    for n in names:
        if rack.nodes[n].earth_ohm is not None:
            a[idx[n], idx[n]] += 1.0 / complex(rack.nodes[n].earth_ohm)
    for k, c in enumerate(rack.conductors):
        ia, ib = idx[c.a], idx[c.b]
        a[ia, n_n + k] += 1.0  # current leaves a
        a[ib, n_n + k] -= 1.0  # and enters b
        a[n_n + k, ia] += 1.0  # u_a - u_b - Z I = -e
        a[n_n + k, ib] -= 1.0
        a[n_n + k, n_n:] -= z[k]
    for n, value in (injections or {}).items():
        rhs[idx[n]] += value
    if fields:
        rhs[n_n:] = -branch_emf(rack, fields, frequency)
    x = np.linalg.solve(a, rhs)
    return Solution(frequency, names, x[:n_n], x[n_n:], rack)


# --- the rack of the exploration ---------------------------------------------

U = 0.04445  # one rack unit, m


def cu(area_mm2: float) -> Tuple[float, float]:
    """``(Ohm/m, radius m)`` of a solid copper core."""
    return RHO_CU / (area_mm2 * 1e-6), math.sqrt(area_mm2 * 1e-6 / math.pi)


@dataclass
class RackOptions:
    """Choices that decide which loops exist. Every value is illustrative."""

    rack_ear_bond_ohm: Optional[float] = 0.05  # None: painted rails, no bond
    ethernet: str = "utp"  # 'utp' (no galvanic path) or 'stp' (shield bonds chassis)
    windfreak_ref_coax: bool = True  # 10 MHz reference from a cluster to each generator
    windfreak_usb_to_server: bool = True
    windfreak_pe: bool = False  # True if a generator's supply ties its chassis to PE
    fridge: bool = True  # a cryostat earthed at another socket
    fridge_coax: bool = True  # False: cryostat signals galvanically isolated
    lines_per_cluster: int = 8  # coax per cluster to the cryostat
    coax_r_per_m: float = 0.03  # braid DC resistance, Ohm/m -- take from the data sheet
    coax_radius_m: float = 0.0013
    usb_shield_r_per_m: float = 0.1  # Ohm/m -- measure or take from the data sheet
    building_earth_ohm: float = 2.0


def qblox_rack(opt: Optional[RackOptions] = None) -> Rack:
    """
    The rack of the question: 2 DC + 2 RF clusters, 4 generators, server, switch.

    Coordinates in m: x across the rack (0..0.6), y front to rear (0..1.0),
    z up. Heights, cable routes, contact resistances and cable counts are
    placeholders to be replaced with the real installation.
    """
    opt = opt or RackOptions()
    pe_r, pe_a = cu(1.0)  # IEC cord PE core
    pdu_r, pdu_a = cu(1.5)
    bond_r, bond_a = cu(6.0)
    bpe_r, bpe_a = cu(2.5)
    rear = 0.85
    nodes = {
        "RACK": Node("RACK", (0.30, 0.95, 0.10)),
        "PDU_PE": Node("PDU_PE", (0.55, 0.95, 1.00)),
        "WALL_PE": Node("WALL_PE", (0.30, 2.50, 0.30), earth_ohm=opt.building_earth_ohm),
    }
    rack_units = {
        "QBX_DC1": 4, "QBX_DC2": 8, "QBX_RF1": 12, "QBX_RF2": 16,
        "SERVER": 30, "SWITCH": 40,
    }
    for name, unit in rack_units.items():
        nodes[name] = Node(name, (0.30, rear, unit * U))
    for k in range(4):
        nodes[f"WF{k + 1}"] = Node(f"WF{k + 1}", (0.10 + 0.13 * k, 0.40, 22 * U))
    cond: List[Conductor] = [
        Conductor("pdu_cord_pe", "PDU_PE", "WALL_PE", pdu_r, pdu_a, "pe_cord",
                  via=[(0.55, 1.20, 0.05), (0.30, 2.40, 0.05)]),
        Conductor("pdu_rack_bond", "PDU_PE", "RACK", bond_r, bond_a, "bond"),
    ]
    for name in rack_units:
        cond.append(Conductor(f"{name}_pe", name, "PDU_PE", pe_r, pe_a, "pe_cord",
                              via=[(0.50, 0.95, nodes[name].pos[2])], r_contact_ohm=0.01))
        if opt.rack_ear_bond_ohm is not None:
            cond.append(Conductor(f"{name}_ears", name, "RACK", 0.0, 0.002, "bond",
                                  via=[(0.02, 0.05, nodes[name].pos[2])],
                                  r_contact_ohm=opt.rack_ear_bond_ohm))
    if opt.ethernet == "stp":
        for name in ("QBX_DC1", "QBX_DC2", "QBX_RF1", "QBX_RF2", "SERVER"):
            cond.append(Conductor(f"{name}_eth", name, "SWITCH", 0.05, 0.003, "stp_shield",
                                  via=[(0.15, 0.90, nodes[name].pos[2])]))
    for k in range(1, 5):
        wf = f"WF{k}"
        if opt.windfreak_ref_coax:
            cond.append(Conductor(f"{wf}_ref", "QBX_RF1", wf, opt.coax_r_per_m, opt.coax_radius_m,
                                  "coax_shield", via=[(0.20, 0.60, 14 * U)], signal="10 MHz ref"))
        if opt.windfreak_usb_to_server:
            cond.append(Conductor(f"{wf}_usb", wf, "SERVER", opt.usb_shield_r_per_m, 0.002,
                                  "usb_shield", via=[(0.10, 0.70, 26 * U)]))
        if opt.windfreak_pe:
            cond.append(Conductor(f"{wf}_pe", wf, "PDU_PE", pe_r, pe_a, "pe_cord",
                                  via=[(0.50, 0.95, 22 * U)], r_contact_ohm=0.01))
    for other in ("QBX_DC1", "QBX_DC2", "QBX_RF2"):
        cond.append(Conductor(f"sync_{other}", "QBX_RF1", other, opt.coax_r_per_m,
                              opt.coax_radius_m, "coax_shield", via=[(0.45, 0.90, 10 * U)],
                              signal="ref / sync"))
    if opt.fridge:
        nodes["FRIDGE"] = Node("FRIDGE", (3.50, 0.50, 2.60))
        nodes["WALL2_PE"] = Node("WALL2_PE", (3.50, 2.50, 0.30))
        top = (0.30, 0.50, 2.10)
        coax_to_fridge = ("QBX_DC1", "QBX_DC2", "QBX_RF1", "QBX_RF2") if opt.fridge_coax else ()
        for name in coax_to_fridge:
            kind = "DC bias / flux" if "DC" in name else "RF drive"
            cond.append(Conductor(f"{name}_to_fridge", name, "FRIDGE", opt.coax_r_per_m,
                                  opt.coax_radius_m, "coax_shield", via=[(0.30, 0.80, 2.0), top],
                                  count=opt.lines_per_cluster, signal=kind))
        for k in range(1, 5 if opt.fridge_coax else 1):
            cond.append(Conductor(f"WF{k}_to_fridge", f"WF{k}", "FRIDGE", opt.coax_r_per_m,
                                  opt.coax_radius_m, "coax_shield", via=[top], signal="pump / LO"))
        cond.append(Conductor("fridge_pe", "FRIDGE", "WALL2_PE", pdu_r, pdu_a, "pe_cord",
                              via=[(3.50, 0.60, 0.05), (3.50, 2.40, 0.05)]))
        cond.append(Conductor("building_pe", "WALL_PE", "WALL2_PE", bpe_r, bpe_a,
                              "building_pe"))
    return Rack(nodes, cond)


@dataclass
class MainsSupply:
    """
    The 230 V supply of the rack's sockets, for the mains-fault scenario.

    Every value is a placeholder: take ``z_ext_ohm`` (the external loop
    impedance Ze at the distribution board) from the network operator or a
    loop-impedance measurement, and the cable data from the installation.
    """

    u0_v: float = 230.0
    z_ext_ohm: complex = 0.25 + 0.10j  # Ze: transformer + supply line + PEN
    db_pos: Point = (0.30, 6.00, 1.50)  # distribution board, for the feeder length
    db_earth_ohm: float = 1.0  # earthing at the main earthing terminal
    feeder_mm2: float = 2.5  # final circuit DB -> sockets, line and PE
    feeder_length_m: float = 25.0
    cord_insulation_mm: float = 0.6  # core insulation of the mains cords


def _cord_type(rack: Rack, c: Conductor, supply: MainsSupply):
    """``line_pe_cable_type`` of a mains cord or socket circuit, R incl. contacts."""
    import groundinsight as gi

    area = math.pi * (1e3 * c.radius_m) ** 2
    length_km = rack.length(c) / 1e3
    r_km = rack.resistance(c) / length_km  # PE core and plug contact
    spacing = 2 * 1e3 * c.radius_m + 2 * supply.cord_insulation_mm
    return gi.line_pe_cable_type(
        c.name, area, spacing_mm=spacing, r_line_ohm_per_km=r_km, r_pe_ohm_per_km=r_km)


def to_groundinsight(rack: Rack, frequencies: Sequence[float],
                     supply: Optional[MainsSupply] = None):
    """
    The same conductor graph as a groundinsight network.

    Nodes with an earth shunt become buses with that electrode, the others
    buses without electrode (``"nan"``). Lengths are routed lengths in km.

    Without ``supply`` every conductor is a grounding conductor with its
    resistance and no phase conductor: the network for checking :func:`solve`
    on conductive injections. With ``supply`` the PE cords and the socket
    circuit carry a line conductor as well (:func:`groundinsight.line_pe_cable_type`),
    and a bus ``DB`` (the distribution board, the supply of
    :func:`groundinsight.solve_fault_loop`) feeds ``WALL_PE`` over the final
    circuit. Shields and bonds carry no line conductor. Field coupling and the
    mutual inductances between ground conductors have no counterpart in
    groundinsight yet.
    """
    import groundinsight as gi

    net = gi.create_network(name="rack", frequencies=list(frequencies))
    buses = {n.name: n.earth_ohm for n in rack.nodes.values()}
    if supply is not None:
        buses["DB"] = supply.db_earth_ohm
    for name, earth in buses.items():
        formula = "nan" if earth is None else f"{complex(earth).real!r} + 0*rho"
        gi.create_bus(name=name, network=net, type=gi.BusType(
            name=name, system_type="lab", voltage_level=0.23, impedance_formula=formula))
    for c in rack.conductors:
        length_km = rack.length(c) / 1e3
        mains = supply is not None and c.kind in ("pe_cord", "building_pe")
        if mains:
            btype = _cord_type(rack, c, supply)
        else:
            btype = gi.BranchType(
                name=c.name, grounding_conductor=True, mutual_impedance_formula="0",
                self_impedance_formula=f"{rack.resistance(c) / length_km!r}*l",
                phase_impedance_formula="nan")
        gi.create_branch(name=c.name, from_bus=c.a, to_bus=c.b, length=length_km,
                         network=net, type=btype)
    if supply is not None:
        r_cu, radius = cu(supply.feeder_mm2)
        feeder = Conductor("feeder", "DB", "WALL_PE", r_cu, radius, "building_pe")
        area = supply.feeder_mm2
        spacing = 2 * 1e3 * radius + 2 * supply.cord_insulation_mm
        gi.create_branch(
            name="feeder", from_bus="DB", to_bus="WALL_PE",
            length=supply.feeder_length_m / 1e3, network=net,
            type=gi.line_pe_cable_type(feeder.name, area, spacing_mm=spacing))
    return net


@dataclass
class MainsFault:
    """Line-to-chassis fault in one instrument, with the voltages a person meets."""

    chassis: str
    i_fault_a: float
    z_loop_ohm: complex
    u_v: Dict[str, complex]  # physical potentials against remote earth
    shield_a: Dict[str, float]  # current per cable in every shield, A
    loop: object  # groundinsight FaultLoopResult

    def touch(self, a: str, b: str) -> float:
        """Prospective touch voltage between two exposed parts ``a`` and ``b``, V."""
        return abs(self.u_v[a] - self.u_v[b])


def mains_fault(rack: Rack, chassis: str, supply: Optional[MainsSupply] = None,
                frequency: float = 50.0) -> MainsFault:
    """
    Solve a bolted line-to-PE fault inside the instrument at ``chassis``.

    The fault current follows from ``U0`` and the loop through the instrument
    cord, PDU cord, socket circuit and ``Ze`` (``groundinsight.solve_fault_loop``);
    it returns over the PE cords, the rack bonds, the signal shields and the
    building earth in parallel.
    """
    import warnings

    import groundinsight as gi

    supply = supply or MainsSupply()
    net = to_groundinsight(rack, [frequency], supply)
    gi.create_fault(name="mains_fault", bus=chassis, network=net)
    with warnings.catch_warnings():
        # floating chassis buses: Z_E of the fault side is defined, but the
        # package reports buses without electrode -- not the subject here
        warnings.simplefilter("ignore", gi.ModelAssumptionWarning)
        loop = gi.solve_fault_loop(net, "mains_fault", "DB", u0=supply.u0_v,
                                   z_src=supply.z_ext_ohm)
    res = loop.result
    u = {b.name: -complex(b.uepr_freq[frequency].real, b.uepr_freq[frequency].imag)
         for b in res.buses}
    counts = {c.name: c.count for c in rack.conductors}
    shields = {c.name for c in rack.conductors if "shield" in c.kind}
    shield_a = {b.name: abs(complex(b.i_s_freq[frequency].real, b.i_s_freq[frequency].imag))
                / counts[b.name] for b in res.branches if b.name in shields}
    return MainsFault(chassis, abs(loop.i_fault[frequency]), loop.z_loop[frequency],
                      u, shield_a, loop)
