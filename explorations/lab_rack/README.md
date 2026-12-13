# Exploration: ground loops of a quantum-control instrument rack

**Status: prototype outside the package.** Nothing here is public API, and
every input (field strengths, cable data, routes, contact resistances) is a
placeholder to be replaced with measured or data-sheet values.

## Question

A 19-inch rack holds two DC and two RF Qblox clusters, four Windfreak
generators, a clock distribution unit (CDU), a control server and an Ethernet
switch. What circuit model
describes how they are connected and earthed, and how large are the currents
that lab fields drive around the ground loops this wiring forms?

## Model

`rack_model.py` describes the installation as a graph of **ground nodes**
(instrument chassis, PDU PE bar, rack frame, wall sockets, cryostat frame)
and **ground conductors** (PE cores of mains cords, rack-ear bonds, coax and
USB shields, optional STP shields, building PE), each routed along a 3D
polyline. Per frequency it solves

$$
u_a - u_b = \sum_c Z_{bc} I_c - e_b, \qquad Z = R + j\omega L_p, \qquad
e_b = -j\omega \int_a^b \mathbf{A}\cdot d\mathbf{l},
$$

with Kirchhoff's current law at every node, by modified nodal analysis.

- `L_p` is the full partial-inductance matrix of the routes, from the thin-wire
  Neumann integral (self terms in closed form). Bundles of identical cables
  are one conductor with `count` cables in parallel.
- `A` is the vector potential of the field. Two sources are implemented: a
  uniform field `B` (stray field of transformers, compressors, pumps), and an
  infinitely long conductor with a net current (a feeder or a motor cable).
  A single branch's EMF depends on the gauge; the sum around a loop is
  `-jωΦ` and does not, so currents are gauge-invariant (tested).
- Current injections at nodes model conductive coupling: protective-conductor
  currents of switch-mode supplies, or a fault elsewhere on the PE.
- For each shield the model reports the current per cable and the series
  noise voltage `I · R_shield`. That voltage is the low-frequency transfer
  impedance of the braid, which appears in series with the signal.

### Default wiring (`qblox_rack`, edit to match the real one)

| Connection | Modelled as | Option |
|---|---|---|
| Clusters, CDU, server, switch → PDU | PE core, 1.0 mm² | always |
| Rack-mounted chassis → rack frame (ears, rails) | contact resistance | `rack_ear_bond_ohm` (None = painted rails) |
| PDU → wall socket; PDU → rack frame | PE core 1.5 mm²; 6 mm² strap | always |
| Ethernet to switch | open (UTP) or shield | `ethernet="utp"/"stp"` |
| 10 MHz reference, CDU → each cluster | coax shield | `cluster_ref_coax` |
| 10 MHz reference, CDU → each generator | coax shield | `windfreak_ref_coax` |
| Generators → server, USB | USB shield | `windfreak_usb_to_server` |
| Generator supply | floating adapter or PE | `windfreak_pe` |
| LINQ, `QBX_DC1`–`QBX_RF1` and `QBX_RF2`–`QBX_DC2` | USB-C shield | `cluster_linq_usb` |
| Cluster outputs and generator outputs → cryostat | coax bundles | `fridge`, `lines_per_cluster` |
| Cryostat → its own socket; building PE between sockets | PE cores | `fridge` |

The real grounding of each instrument must come from the manufacturer's
documentation or a measurement, not from this table. That covers whether its
connector grounds are bonded to the chassis, whether its supply is earthed,
and which connectors the wiring actually uses.

## Checks (`test_rack_model.py`, 7 tests)

| Check | Second method | Agreement |
|---|---|---|
| Loop current in a uniform field | Faraday, `I = -jωBA / R` | 1e-9 |
| Gauge invariance | two vector-potential origins | currents equal, potentials differ |
| Loop near a long wire | `Φ = μ0 I h ln((d+s)/d) / 2π` | 1e-6 |
| Loop inductance from `L_p` | Grover's square-loop formula | within 3 % |
| Conductive injection, resistive | groundinsight `run_fault` on the same graph (`to_groundinsight`) | 1e-9 |
| 230 V mains fault (`mains_fault`, fault in `QBX_DC1` and in `SERVER`) | fully coupled oracle `tests/_reference_mna.solve_coupled`: line, PE, shields and electrodes solved together, EMF as excitation | 1e-9 in `I_F`, potentials and every shield current |

## Results with the placeholder inputs

> **Stale:** the numbers below predate the CDU and the LINQ links (the
> reference then came from `QBX_RF1` over coax). Rerun the script for current
> values.

`poetry run python explorations/lab_rack/example_qblox_rack.py`, 1 µT RMS stray
field, 0.03 Ω/m coax braid:

- **The dominant loop runs through the cryostat**: rack PE → wall socket →
  building PE → cryostat socket → cryostat → coax shields → rack (about 7 m²).
  At 50 Hz, with the field along its worst axis, the loop carries 17.8 mA in
  the PE cords. The generator coax (single cables, longest unshared run) carry
  up to 0.9 mA each, about 121 µV series noise. The 8-line cluster bundles
  share their part of the current.
- **Removing the cryostat connection** cuts the worst coax noise from 121 µV
  to 29 µV (then on a generator USB shield). USB isolators, STP versus UTP
  Ethernet and the rack-ear bond barely change it (±10 %), because they only
  rearrange small loops inside the rack.
- **Above about 1 kHz the loop is inductive.** The current per cable becomes
  independent of frequency, about 1.3 mA per DC-cluster line for 1 µT. The
  coupling of a fixed field therefore does not fall off at switching-supply
  frequencies.
- **Protective-conductor currents** (1 mA per chassis, illustrative) return
  partly through the cryostat path: about 64 µA per generator coax, 8 µV.

These numbers rank wiring choices; they are not predictions for a specific
lab until the stray field is measured and the cable data replaced.

## Mains fault in an instrument (scenario F)

> **Stale:** the table and figures below predate the CDU and the LINQ links.

`mains_fault(rack, chassis)` solves a bolted 230 V line-to-chassis fault with
`groundinsight.solve_fault_loop`. The fault current follows from `U0` and the
loop through the external loop impedance `Ze`, the socket circuit, the PDU cord
and the instrument cord. It returns in parallel over the PE cords, the rack
bonds, the signal shields and the building earth. In the export
(`to_groundinsight(..., supply=MainsSupply())`) every mains cord and the socket
circuit carry a line conductor (`line_pe_cable_type`, contact resistance in
both cores). A bus `DB` (the distribution board with the main earthing
terminal, MET) feeds the wall socket over 25 m of 2.5 mm² cable. Shields and
bonds carry no line conductor. Lengths are routed lengths in km.

Placeholders: `Ze` = 0.25 + 0.10j Ω, MET electrode 1 Ω, building electrode at
the socket 2 Ω, cord core insulation 0.6 mm, nominal (not IEC 60228 maximum)
resistances. The protective device is assumed to be a B16 MCB with
`I_a` = 80 A (5 × In, the top of the type-B instantaneous range). Results:

| | baseline | cryostat signals isolated (PE only) | no rack-ear bond |
|---|---|---|---|
| fault current | 334–344 A | 330–339 A | 329–344 A |
| loop impedance `Z_s` | 0.67–0.69 Ω | 0.68–0.70 Ω | 0.67–0.70 Ω |
| B16 disconnects (`Z_s·I_a ≤ U0`) | yes, every instrument | yes | yes |
| rack ↔ MET (prospective touch voltage) | 62–63 V | 63.5–65 V | 61–63 V |
| faulted chassis ↔ rack | 1.2–5.9 V | 1.6–5.8 V | 1.8–9.2 V |
| rack ↔ cryostat frame | 0.3–0.8 V | **9.6–9.9 V** | 0.1–0.9 V |
| largest shield current | 129 A (sync coax at `QBX_DC2`) | 166 A | 143 A |

What this says, with the placeholders:

- **The breaker, not the bonding, is what protects.** The rack rises about
  62 V above the main earthing terminal, above the 50 V conventional limit, so
  safety relies on automatic disconnection. With 340 A against an 80 A
  instantaneous threshold, a B16 trips well within 0.4 s. A slower device
  (fuse, C or D curve, an RCD-less PDU breaker of higher rating) or a higher
  `Ze` must be checked with the real values.
- **Signal shields carry a large share of the fault current.** The roughly
  1 m of 10 MHz/sync coax between clusters has lower resistance than a
  cluster's 1 mm² cord PE plus plug contact. So up to 129 A (166 A with the
  cryostat isolated) flows in one braid. Treating the braid as copper of equal
  resistance (0.57 mm²) and taking k = 115 (Cu/PVC; the cable's own insulation
  may differ), the adiabatic limit is (k·S)² ≈ 4300 A²s. At 0.1 s the braid sees
  1660 A²s (2770 A²s isolated), which is inside the limit. A device that
  takes 0.4 s would exceed it for the isolated case. The USB shields
  (0.17 mm² equivalent, limit about 390 A²s) see up to 165 A²s for a server fault.
- **The cryostat coax bond the cryostat to the rack.** With them, rack and
  cryostat stay within 1 V of each other during the fault. With the signals
  isolated, a person touching both meets about 10 V. That is below 50 V, but
  it shows that isolation transfers the bonding job to the building PE.

## Drawings

`Rack.draw_grounding_circuit()` draws the network as a wiring diagram. It has
columns for building, rack, instruments, generators and cryostat, and within a
column the nodes follow their height in the rack. Conductors are coloured by
kind and labelled with their resistance, earth electrodes carry their
resistance, and with `supply=MainsSupply()` the distribution board, the 230 V
source with `Ze` and the feeder are drawn too. Pass `currents=` (from
`Solution.currents()` or `MainsFault.currents()`) to colour and label the
conductors by current instead.

`Rack.draw_lab_layout()` draws the room in 3D: the cabinet as a wireframe,
instrument bodies and the cryostat as boxes, and every conductor along the
polyline the field calculation integrates over. `region="rack"` zooms on the
cabinet. `fields=` draws the field sources, and `currents=` colours the
routes by current.

```python
import rack_model as rm

rack = rm.qblox_rack()
supply = rm.MainsSupply()
fault = rm.mains_fault(rack, "QBX_DC1", supply)
rack.draw_grounding_circuit(currents=fault.currents(), supply=supply)
rack.draw_lab_layout(region="rack",
                     currents=rm.solve(rack, 50.0, [rm.UniformField((0, 1e-6, 0))]).currents())
```

Box sizes (rack units per instrument) are drawing placeholders. The zoomed view
showed that the first version routed the rack-ear bonds diagonally through the
cabinet and the cords diagonally to a single PDU point. Both now follow the
frame and the PDU's PE bar. The numbers in this README are from the corrected
routes; the changes were within about 10 %, apart from the
line-current case, where the rack–PDU strap current rose from 0.9 mA to 1.6 mA.

## Mapping onto groundinsight, and what is missing

| Rack concept | groundinsight today | Gap |
|---|---|---|
| Chassis, PE bars, sockets | `Bus`; no electrode = `impedance_formula="nan"` | none |
| Building earth | `Bus` with an electrode | none |
| PE cords, shields, bonds | `Branch` with `grounding_conductor=True` | none for R; no geometry |
| Conductive injection | `Source` + `Fault` (current enters at the source, leaves at the fault) | one source-to-fault pair per solve; leakage at many chassis needs superposition |
| Field-induced EMF in a branch | none | **new excitation** |
| Mutual inductance between ground conductors | none (only phase → shield via `Z_m`) | **coupled branches** |
| Capacitive paths (Y capacitors, adapters, UTP) | none in the stationary solver | shunt/series capacitance |
| Mains fault inside an instrument (230 V) | `solve_fault_loop` + `line_pe_cable_type` (this branch is rebased on `feature/lv-fault-loop`) | none for 50 Hz |

### Proposed package changes, in order of value

1. **External-field excitation.** An optional per-branch EMF table
   `Branch.emf: {f: complex}`, stamped as the Norton pair `±e/Z_self`. The
   assembly already does this for the phase coupling (`_add_mutual_currents`),
   so the change is local: model field, serialisation, fingerprint, and the
   `+e/Z` term in `compute_branch_currents`. A helper computes `emf` from
   branch routes and a field, as `branch_emf` does here.
2. **Optional geometry.** `Bus.position` and `Branch.route` (polyline), used
   only by that helper and for plotting. Without them, users give `emf`
   directly.
3. **Coupled grounding conductors.** A `MutualCoupling(branch_a, branch_b,
   formula)` element. With it the branch impedance matrix is no longer
   diagonal, and the nodal elimination becomes `Y = A Z⁻¹ Aᵀ`. That is
   still sparse for the few coupled bundles of a rack, but it touches the
   kernel and its fingerprint, so it needs its own design review. Below about
   1 kHz it can be skipped: the loops are resistive.
4. **Capacitive branches** (`C` between nodes) for supplies with Y capacitors
   and for galvanically isolated links, needed above a few kHz.

## Limits

Quasi-static (runs much shorter than a wavelength, below about 10 MHz here).
Shields are single conductors: no skin effect, transfer impedance equal to
the DC braid resistance, and the inner conductor is not modelled. Thin-wire
partial inductances with a reduced kernel, accurate to a few per cent for
segments that share an endpoint. No capacitive coupling. The field is
prescribed, not computed from its source geometry (except for the long
straight conductor).
