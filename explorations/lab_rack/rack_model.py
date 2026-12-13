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
    group: str = "other"  # building | rack | instrument | generator | cryostat (drawing only)
    box: Optional[Tuple[Point, Point]] = None  # body for the 3D drawing: min and max corner


#: Drawing style per conductor kind: colour, line style, base width, legend label.
KIND_STYLE = {
    "pe_cord": ("#3a9d23", "-", 1.6, "PE core of a mains cord"),
    "building_pe": ("#3a9d23", "--", 2.0, "building PE / socket circuit"),
    "bond": ("#6b6b6b", "-", 2.4, "bond (rack ears, strap)"),
    "coax_shield": ("#1f5fbf", "-", 1.2, "coax shield"),
    "usb_shield": ("#8a3fbf", "-", 1.2, "USB shield"),
    "stp_shield": ("#e08a00", "-", 1.2, "STP Ethernet shield"),
}
GROUP_ORDER = ("building", "rack", "instrument", "generator", "cryostat", "other")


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

    def draw_grounding_circuit(self, ax=None, currents: Optional[Dict[str, float]] = None,
                               supply: Optional[MainsSupply] = None, labels: bool = True):
        """
        Draw the grounding network as a schematic (wiring diagram).

        Nodes are placed in columns by ``Node.group`` (building, rack,
        instruments, generators, cryostat) and, within a column, top to bottom
        by their height in the room, so the diagram reads like the rack.
        Conductors are coloured by kind; a bundle is labelled ``n x``. Nodes
        with an earth shunt get an earth symbol with its resistance.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw into; a new figure is made without one.
        currents : dict of str to float, optional
            Current per conductor in A (bundle total), e.g. from
            :meth:`Solution.currents` or :meth:`MainsFault.currents`. Given,
            line widths and colours show the current and the labels give it
            per cable; otherwise the labels give the resistance.
        supply : MainsSupply, optional
            Draw the distribution board ``DB`` with the 230 V source and
            ``Ze``, and the feeder to the wall socket; cords then carry L+PE.
        labels : bool, optional
            Label every conductor. Defaults to ``True``.

        Returns
        -------
        matplotlib.axes.Axes
        """
        return _draw_circuit(self, ax, currents, supply, labels)

    def draw_lab_layout(self, ax=None, currents: Optional[Dict[str, float]] = None,
                        fields: Sequence = (), supply: Optional[MainsSupply] = None,
                        elev: float = 22.0, azim: float = -58.0, region: str = "room"):
        """
        Draw the room in 3D: rack, instrument bodies, cryostat, cable routes.

        Every conductor is drawn along its routed polyline (node, ``via``
        points, node), so the loops the model integrates the field over are
        the loops on screen. Bundles are drawn thicker.

        Parameters
        ----------
        ax : mpl_toolkits.mplot3d.Axes3D, optional
            3D axes to draw into; a new figure is made without one.
        currents : dict of str to float, optional
            Current per conductor in A; given, conductors are coloured by it
            on a logarithmic scale instead of by kind.
        fields : sequence, optional
            ``UniformField`` (drawn as an arrow) and ``LineCurrent`` (drawn
            as a red dash-dot line through the room) sources.
        supply : MainsSupply, optional
            Draw the distribution board and the feeder to the wall socket.
        elev, azim : float, optional
            View angles in degrees.
        region : {'room', 'rack'}, optional
            ``'room'`` (default) shows everything; ``'rack'`` zooms on the
            cabinet, draws cables that leave it up to its boundary and labels
            the nodes on leaders beside it.

        Returns
        -------
        mpl_toolkits.mplot3d.Axes3D
        """
        if region not in ("room", "rack"):
            raise ValueError(f"region must be 'room' or 'rack', got {region!r}.")
        return _draw_layout(self, ax, currents, fields, supply, elev, azim, region)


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

    def currents(self) -> Dict[str, float]:
        """``|I|`` per conductor in A (bundle total), for the drawings."""
        return {c.name: float(abs(i)) for c, i in zip(self.rack.conductors, self.current, strict=True)}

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
    cluster_ref_coax: bool = True  # 10 MHz reference from the CDU to each cluster
    cluster_linq_usb: bool = True  # LINQ USB-C, QBX_DC1-QBX_RF1 and QBX_RF2-QBX_DC2
    windfreak_ref_coax: bool = True  # 10 MHz reference from the CDU to each generator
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
    The rack of the question: 2 DC + 2 RF clusters, 4 generators, server, switch,
    and a clock distribution unit (CDU) that sends the 10 MHz reference to the
    clusters and the generators.

    Coordinates in m: x across the rack (0..0.6), y front to rear (0..1.0),
    z up. Heights, cable routes, contact resistances and cable counts are
    placeholders to be replaced with the real installation.
    """
    opt = opt or RackOptions()
    pe_r, pe_a = cu(1.0)  # IEC cord PE core
    pdu_r, pdu_a = cu(1.5)
    bond_r, bond_a = cu(6.0)
    # bond_r, bond_a = cu(16.0)
    bpe_r, bpe_a = cu(2.5)
    rear = 0.85
    nodes = {
        "RACK": Node("RACK", (0.30, 0.95, 0.10), group="rack"),
        "PDU_PE": Node("PDU_PE", (0.55, 0.95, 1.00), group="rack"),
        "WALL_PE": Node("WALL_PE", (0.30, 2.50, 0.30), earth_ohm=opt.building_earth_ohm,
                        group="building"),
    }
    rack_units = {
        "QBX_DC1": 42, "QBX_DC2": 21, "QBX_RF1": 37, "QBX_RF2": 26,
        "SERVER": 2, "SWITCH": 28, "CDU": 32,
    }
    # body heights in rack units, for the drawing only -- placeholders
    height_u = {"QBX_DC1": 2, "QBX_DC2": 2, "QBX_RF1": 2, "QBX_RF2": 2, "SERVER": 2, "SWITCH": 1,
                "CDU": 1}
    for name, unit in rack_units.items():
        z0 = unit * U - height_u[name] * U / 2
        nodes[name] = Node(name, (0.30, rear, unit * U), group="instrument",
                           box=((0.06, 0.05, z0), (0.54, rear, z0 + height_u[name] * U)))
    for k in range(4):
        x = 0.10 + 0.13 * k
        nodes[f"WF{k + 1}"] = Node(f"WF{k + 1}", (x, 0.40, 22 * U), group="generator",
                                   box=((x - 0.05, 0.30, 22 * U - 0.02), (x + 0.05, 0.45, 22 * U + 0.02)))
    cond: List[Conductor] = [
        Conductor("pdu_cord_pe", "PDU_PE", "WALL_PE", pdu_r, pdu_a, "pe_cord",
                  via=[(0.55, 1.20, 0.05), (0.30, 2.40, 0.05)]),
        Conductor("pdu_rack_bond", "PDU_PE", "RACK", bond_r, bond_a, "bond"),
    ]
    for name in rack_units:
        z = nodes[name].pos[2]
        # cord to the PDU outlet at the same height, then along the PDU's PE bar
        cond.append(Conductor(f"{name}_pe", name, "PDU_PE", pe_r, pe_a, "pe_cord",
                              via=[(0.50, 0.95, z), (0.55, 0.95, z)], r_contact_ohm=0.01))
        if opt.rack_ear_bond_ohm is not None:
            # ear screw on the front rail, down the rail, along the frame to the stud
            cond.append(Conductor(f"{name}_ears", name, "RACK", 0.0, 0.002, "bond",
                                  via=[(0.02, 0.05, z), (0.02, 0.05, 0.10), (0.02, 0.95, 0.10)],
                                  r_contact_ohm=opt.rack_ear_bond_ohm))
    if opt.ethernet == "stp":
        for name in ("QBX_DC1", "QBX_DC2", "QBX_RF1", "QBX_RF2", "SERVER"):
            cond.append(Conductor(f"{name}_eth", name, "SWITCH", 0.05, 0.003, "stp_shield",
                                  via=[(0.15, 0.90, nodes[name].pos[2])]))
    for k in range(1, 5):
        wf = f"WF{k}"
        if opt.windfreak_ref_coax:
            cond.append(Conductor(f"{wf}_ref", "CDU", wf, opt.coax_r_per_m, opt.coax_radius_m,
                                  "coax_shield", via=[(0.20, 0.60, 14 * U)], signal="10 MHz ref"))
        if opt.windfreak_usb_to_server:
            cond.append(Conductor(f"{wf}_usb", wf, "SERVER", opt.usb_shield_r_per_m, 0.002,
                                  "usb_shield", via=[(0.10, 0.70, 26 * U)]))
        if opt.windfreak_pe:
            cond.append(Conductor(f"{wf}_pe", wf, "PDU_PE", pe_r, pe_a, "pe_cord",
                                  via=[(0.50, 0.95, 22 * U)], r_contact_ohm=0.01))
    if opt.cluster_ref_coax:
        # CDU rear panel, down or up the rear right of the cabinet to each cluster
        z_cdu = nodes["CDU"].pos[2]
        for name in ("QBX_DC1", "QBX_DC2", "QBX_RF1", "QBX_RF2"):
            cond.append(Conductor(f"ref_{name}", "CDU", name, opt.coax_r_per_m,
                                  opt.coax_radius_m, "coax_shield",
                                  via=[(0.45, 0.90, z_cdu), (0.45, 0.90, nodes[name].pos[2])],
                                  signal="10 MHz ref"))
    if opt.cluster_linq_usb:
        # LINQ (USB-C) between paired clusters, down the rear left of the cabinet
        for a, b in (("QBX_DC1", "QBX_RF1"), ("QBX_RF2", "QBX_DC2")):
            cond.append(Conductor(f"linq_{a}_{b}", a, b, opt.usb_shield_r_per_m, 0.002,
                                  "usb_shield",
                                  via=[(0.15, 0.90, nodes[a].pos[2]),
                                       (0.15, 0.90, nodes[b].pos[2])],
                                  signal="LINQ"))
    if opt.fridge:
        fridge_x, fridge_y, fridge_z = 2.0, 0.5, 2.6 # 3.50, 0.50, 2.60
        fridge_wx = 0.8
        fridge_wy = 0.8
        wall_dist = 2.0
        nodes["FRIDGE"] = Node("FRIDGE", (fridge_x, fridge_y, fridge_z), group="cryostat",
                               box=((fridge_x - fridge_wx / 2, fridge_y - fridge_wy / 2, 0.0), 
                                    (fridge_x + fridge_wx / 2, fridge_y + fridge_wy / 2, fridge_z)))
        nodes["WALL2_PE"] = Node("WALL2_PE", (fridge_x, fridge_y + wall_dist, 0.30), group="building")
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
                              via=[(fridge_x, fridge_y + 0.1, 0.05),
                                   (fridge_x, fridge_y + wall_dist - 0.1, 0.05)]))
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

    def currents(self, frequency: float = 50.0) -> Dict[str, float]:
        """``|I|`` in every grounding conductor (bundle total) and the feeder, A."""
        out = {}
        for b in self.loop.result.branches:
            value = b.i_s_freq[frequency]
            out[b.name] = abs(complex(value.real, value.imag))
        return out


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


# --- drawings -------------------------------------------------------------------


def _new_axes(ax, projection=None, size=(12, 8)):
    """``ax``, or the axes of a new figure."""
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=size)
    return fig.add_subplot(111, projection=projection)


def _current_scale(currents: Dict[str, float]):
    """A logarithmic colour normalisation over the non-zero currents."""
    from matplotlib.colors import LogNorm

    positive = [v for v in currents.values() if v > 0]
    top = max(positive) if positive else 1.0
    return LogNorm(vmin=max(min(positive, default=top * 1e-6), top * 1e-6), vmax=top)


def _schematic_positions(rack: Rack, supply) -> Dict[str, Tuple[float, float]]:
    """Column per group, rows by height in the room (top of the rack on top)."""
    groups: Dict[str, List[Node]] = {}
    nodes = list(rack.nodes.values())
    if supply is not None:
        nodes.append(Node("DB", supply.db_pos, supply.db_earth_ohm, group="building"))
    for node in nodes:
        groups.setdefault(node.group if node.group in GROUP_ORDER else "other", []).append(node)
    used = [g for g in GROUP_ORDER if g in groups]
    pos = {}
    for col, g in enumerate(used):
        members = sorted(groups[g], key=lambda n: (-n.pos[2], n.pos[0], n.name))
        for row, node in enumerate(members):
            y = 0.5 if len(members) == 1 else 1.0 - row / (len(members) - 1)
            pos[node.name] = (col * 3.0, y * max(len(members) - 1, 1) * 1.2)
    # the cryostat above everything: its bundles then do not cross the
    # generator column on their way from the instruments
    top = max(y for _, y in pos.values())
    for node in groups.get("cryostat", []):
        pos[node.name] = (pos[node.name][0], top + 1.2)
    return pos


def _earth_symbol(ax, x, y, label):
    """An earth-electrode symbol left of the node at ``(x, y)``, with its resistance."""
    xe = x - 1.0
    ax.plot([x - 0.5, xe, xe], [y, y, y - 0.3], color="k", lw=1.0, zorder=2)
    for k, half in enumerate((0.16, 0.10, 0.04)):
        yy = y - 0.3 - 0.06 * k
        ax.plot([xe - half, xe + half], [yy, yy], color="k", lw=1.2, zorder=2)
    ax.text(xe - 0.22, y - 0.12, label, fontsize=7, ha="right", va="center")


def _edge(ax, p, q, rad, color, ls, lw, label, alpha=1.0, t=0.5):
    """One curved conductor with its label at the curve parameter ``t``."""
    from matplotlib.patches import FancyArrowPatch

    ax.add_patch(FancyArrowPatch(
        p, q, arrowstyle="-", connectionstyle=f"arc3,rad={rad}", color=color,
        linestyle=ls, linewidth=lw, alpha=alpha, zorder=1, shrinkA=14, shrinkB=14))
    if label:
        # control point of matplotlib's arc3 and the quadratic Bezier at t
        dx, dy = q[0] - p[0], q[1] - p[1]
        cx = (p[0] + q[0]) / 2 + rad * dy
        cy = (p[1] + q[1]) / 2 - rad * dx
        mx = (1 - t) ** 2 * p[0] + 2 * t * (1 - t) * cx + t**2 * q[0]
        my = (1 - t) ** 2 * p[1] + 2 * t * (1 - t) * cy + t**2 * q[1]
        ax.text(mx, my, label, fontsize=6, ha="center", va="center", color=color,
                bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.8})


def _edge_label(rack, c, currents, supply):
    """Resistance or current label of one conductor."""
    bundle = f"{c.count}x " if c.count > 1 else ""
    if currents is not None:
        amps = currents.get(c.name, 0.0) / c.count
        text = f"{amps:.3g} A" if amps >= 1 else f"{1e3 * amps:.3g} mA"
        return f"{bundle}{text}"
    line = "L+" if supply is not None and c.kind in ("pe_cord", "building_pe") else ""
    return f"{bundle}{line}{1e3 * rack.resistance(c) * c.count:.0f} m\u03a9"


def _draw_circuit(rack: Rack, ax, currents, supply, labels):
    """Implementation of :meth:`Rack.draw_grounding_circuit`."""
    import matplotlib.cm as cm
    from matplotlib.lines import Line2D

    ax = _new_axes(ax, size=(14, 9))
    pos = _schematic_positions(rack, supply)
    norm = _current_scale(currents) if currents else None
    pairs: Dict[Tuple[str, str], int] = {}
    for n_edge, c in enumerate(rack.conductors):
        key = tuple(sorted((c.a, c.b)))
        k = pairs.get(key, 0)
        pairs[key] = k + 1
        p, q = pos[c.a], pos[c.b]
        same_column = abs(p[0] - q[0]) < 1e-9
        rad = (0.35 if same_column else 0.08) + 0.18 * k
        color, ls, lw, _ = KIND_STYLE.get(c.kind, ("k", "-", 1.0, c.kind))
        if norm is not None:
            amps = currents.get(c.name, 0.0)
            color = cm.viridis(norm(max(amps, norm.vmin)))
            lw = 0.6 + 3.0 * float(norm(max(amps, norm.vmin)))
        label = _edge_label(rack, c, currents, supply) if labels else ""
        _edge(ax, p, q, rad, color, ls, lw * (1 + 0.15 * (c.count - 1) ** 0.5), label,
              t=(0.5, 0.35, 0.65)[n_edge % 3])
    if supply is not None:
        color, ls, lw, _ = KIND_STYLE["building_pe"]
        feeder_label = f"feeder L+PE {supply.feeder_length_m:g} m"
        if currents is not None and "feeder" in currents:
            feeder_label = f"feeder PE {currents['feeder']:.3g} A"
        _edge(ax, pos["DB"], pos["WALL_PE"], 0.1, color, ls, lw, feeder_label if labels else "")
        from matplotlib.patches import Circle

        x, y = pos["DB"]
        ax.add_patch(Circle((x, y + 0.75), 0.22, fill=False, lw=1.2))
        ax.text(x, y + 0.75, "~", ha="center", va="center", fontsize=12)
        ax.plot([x, x], [y + 0.53, y + 0.2], color="k", lw=1.0)
        ax.text(x + 0.35, y + 0.75, f"U0 = {supply.u0_v:g} V\nZe = {supply.z_ext_ohm:.3g} \u03a9",
                ha="left", va="center", fontsize=7)
    earth = dict((n.name, n.earth_ohm) for n in rack.nodes.values())
    if supply is not None:
        earth["DB"] = supply.db_earth_ohm
    for name, (x, y) in pos.items():
        ax.text(x, y, name, ha="center", va="center", fontsize=8, zorder=3,
                bbox={"boxstyle": "round,pad=0.3", "fc": "#f4f4f4", "ec": "#333333"})
        if earth.get(name) is not None:
            _earth_symbol(ax, x, y, f"{complex(earth[name]).real:g} \u03a9")
    handles = [Line2D([], [], color=st[0], ls=st[1], lw=st[2], label=st[3])
               for kind, st in KIND_STYLE.items() if any(c.kind == kind for c in rack.conductors)]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3,
              fontsize=7, frameon=False)
    if norm is not None:
        sm = cm.ScalarMappable(norm=norm, cmap="viridis")
        ax.figure.colorbar(sm, ax=ax, shrink=0.6, label="current (bundle total), A")
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 1.8, max(xs) + 1.0)
    ax.set_ylim(min(ys) - 0.8, max(ys) + (1.3 if supply is not None else 0.6))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Grounding circuit -- " + (
        "currents in PE, bonds and shields (per cable)" if currents
        else "resistances (bundle: per cable)"))
    return ax


def _box_faces(lo: Point, hi: Point):
    """The six faces of an axis-aligned box."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    c = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    idx = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 3, 7, 4)]
    return [[c[i] for i in face] for face in idx]


def _rack_frame(ax, lo=(0.0, 0.0, 0.0), hi=(0.6, 1.0, 2.0)):
    """Wireframe of the 19-inch cabinet."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    for xa, ya in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        ax.plot([xa, xa], [ya, ya], [z0, z1], color="#999999", lw=0.8)
    for z in (z0, z1):
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], [z] * 5, color="#999999", lw=0.8)


def _draw_fields(ax, fields, lo, hi):
    """Uniform fields as an arrow at a corner, line currents as long lines."""
    for f in fields:
        if isinstance(f, UniformField):
            b = np.real(np.asarray(f.b_t, dtype=complex))
            if np.linalg.norm(b) > 0:
                d = 0.6 * b / np.linalg.norm(b)
                ax.quiver(lo[0], lo[1], hi[2], *d, color="crimson", lw=2)
                ax.text(lo[0], lo[1], hi[2] + 0.25, rf"B {1e6 * np.linalg.norm(b):.3g} $\mu$T",
                        color="crimson", fontsize=8)
        elif isinstance(f, LineCurrent):
            s = np.asarray(f.direction, dtype=float)
            s = s / np.linalg.norm(s)
            span = float(np.linalg.norm(np.asarray(hi) - np.asarray(lo)))
            p = np.asarray(f.point, dtype=float)
            ends = np.array([p - span * s, p + span * s])
            ends = np.clip(ends, lo, hi)
            ax.plot(*ends.T, color="crimson", ls="-.", lw=1.5)
            ax.text(*ends[1], f"{abs(f.current_a):.3g} A", color="crimson", fontsize=8)


RACK_BOX = ((0.0, 0.0, 0.0), (0.6, 1.0, 2.0))


def _inside(p, lo, hi) -> bool:
    """Whether point ``p`` lies in the box ``lo``..``hi``."""
    return all(lo[i] - 1e-9 <= p[i] <= hi[i] + 1e-9 for i in range(3))


def _staggered_labels(ax, nodes, x_label):
    """Node labels on leaders at ``x_label``, pushed apart vertically."""
    placed: List[float] = []
    for node in sorted(nodes, key=lambda n: n.pos[2]):
        z = node.pos[2]
        while any(abs(z - other) < 0.05 for other in placed):
            z += 0.05
        placed.append(z)
        ax.plot([node.pos[0], x_label], [node.pos[1], node.pos[1]], [node.pos[2], z],
                color="#888888", lw=0.4)
        ax.text(x_label, node.pos[1], z, f" {node.name}", fontsize=7)


def _draw_layout(rack: Rack, ax, currents, fields, supply, elev, azim, region="room"):
    """Implementation of :meth:`Rack.draw_lab_layout`."""
    import matplotlib.cm as cm
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    ax = _new_axes(ax, projection="3d", size=(13, 9))
    _rack_frame(ax)
    face = {"instrument": "#4c78a8", "generator": "#f58518", "cryostat": "#b0b0b0"}
    for node in rack.nodes.values():
        if node.box is not None:
            ax.add_collection3d(Poly3DCollection(
                _box_faces(*node.box), facecolor=face.get(node.group, "#cccccc"),
                edgecolor="#555555", linewidths=0.3, alpha=0.18))
    norm = _current_scale(currents) if currents else None
    zoom = region == "rack"
    for c in rack.conductors:
        pts = rack.route(c)
        if zoom:  # cables that leave the cabinet end at its boundary
            pts = np.clip(pts, RACK_BOX[0], RACK_BOX[1])
        color, ls, lw, _ = KIND_STYLE.get(c.kind, ("k", "-", 1.0, c.kind))
        if norm is not None:
            color = cm.viridis(norm(max(currents.get(c.name, 0.0), norm.vmin)))
        ax.plot(*pts.T, color=color, ls=ls, lw=lw * (1 + 0.4 * (c.count - 1) ** 0.5))
    points = [n.pos for n in rack.nodes.values()]
    if zoom:
        inside = [n for n in rack.nodes.values() if _inside(n.pos, *RACK_BOX)]
        for node in inside:
            ax.scatter(*node.pos, color="k", s=14, depthshade=False)
        _staggered_labels(ax, inside, RACK_BOX[1][0] + 0.08)
        lo, hi = np.array(RACK_BOX[0]), np.array(RACK_BOX[1]) + np.array([0.3, 0.0, 0.1])
        return _finish_layout(ax, rack, currents, norm, fields, lo, hi, elev, azim,
                              "Rack: instruments, bonds and cable routes")
    if supply is not None:
        db = np.array([supply.db_pos, rack.nodes["WALL_PE"].pos])
        ax.plot(*db.T, color=KIND_STYLE["building_pe"][0], ls=":", lw=1.5)
        ax.scatter(*supply.db_pos, color="k", marker="s", s=30)
        ax.text(*supply.db_pos, "  DB", fontsize=8)
        points.append(supply.db_pos)
    for node in rack.nodes.values():
        marker = "v" if node.earth_ohm is not None else "o"
        ax.scatter(*node.pos, color="k", s=14, marker=marker, depthshade=False)
        ax.text(*node.pos, f" {node.name}", fontsize=7)
    allpts = np.vstack([np.asarray(points)] + [rack.route(c) for c in rack.conductors])
    lo, hi = allpts.min(axis=0), allpts.max(axis=0)
    lo[2] = 0.0
    return _finish_layout(ax, rack, currents, norm, fields, lo, hi, elev, azim,
                          "Lab layout: rack, instruments, cryostat and cable routes")


def _finish_layout(ax, rack, currents, norm, fields, lo, hi, elev, azim, title):
    """Fields, limits, aspect, view, legend or colour bar, title."""
    import matplotlib.cm as cm
    from matplotlib.lines import Line2D

    _draw_fields(ax, fields, lo, hi)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(np.maximum(hi - lo, 0.1))
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.view_init(elev=elev, azim=azim)
    if norm is not None:
        sm = cm.ScalarMappable(norm=norm, cmap="viridis")
        ax.figure.colorbar(sm, ax=ax, shrink=0.55, label="current (bundle total), A")
    else:
        handles = [Line2D([], [], color=st[0], ls=st[1], lw=st[2], label=st[3])
                   for kind, st in KIND_STYLE.items()
                   if any(c.kind == kind for c in rack.conductors)]
        ax.legend(handles=handles, loc="upper left", fontsize=7, frameon=False)
    ax.set_title(title)
    return ax
