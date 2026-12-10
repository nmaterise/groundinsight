# Exploration: ground loops of a quantum-control instrument rack

**Status: prototype outside the package.** Nothing here is public API, and
every input (field strengths, cable data, routes, contact resistances) is a
placeholder to be replaced with measured or data-sheet values.

## Question

A 19-inch rack holds two DC and two RF Qblox clusters, four Windfreak
generators, a control server and an Ethernet switch. What circuit model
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
| Clusters, server, switch → PDU | PE core, 1.0 mm² | always |
| Rack-mounted chassis → rack frame (ears, rails) | contact resistance | `rack_ear_bond_ohm` (None = painted rails) |
| PDU → wall socket; PDU → rack frame | PE core 1.5 mm²; 6 mm² strap | always |
| Ethernet to switch | open (UTP) or shield | `ethernet="utp"/"stp"` |
| 10 MHz reference, cluster → each generator | coax shield | `windfreak_ref_coax` |
| Generators → server, USB | USB shield | `windfreak_usb_to_server` |
| Generator supply | floating adapter or PE | `windfreak_pe` |
| Ref/sync between clusters | coax shields | always |
| Cluster outputs and generator outputs → cryostat | coax bundles | `fridge`, `lines_per_cluster` |
| Cryostat → its own socket; building PE between sockets | PE cores | `fridge` |

The real grounding of each instrument must come from the manufacturer's
documentation or a measurement, not from this table. That covers whether its
connector grounds are bonded to the chassis, whether its supply is earthed,
and which connectors the wiring actually uses.

## Checks (`test_rack_model.py`, 5 tests)

| Check | Second method | Agreement |
|---|---|---|
| Loop current in a uniform field | Faraday, `I = -jωBA / R` | 1e-9 |
| Gauge invariance | two vector-potential origins | currents equal, potentials differ |
| Loop near a long wire | `Φ = μ0 I h ln((d+s)/d) / 2π` | 1e-6 |
| Loop inductance from `L_p` | Grover's square-loop formula | within 3 % |
| Conductive injection, resistive | groundinsight `run_fault` on the same graph (`to_groundinsight`) | 1e-9 |

## Results with the placeholder inputs

`poetry run python explorations/lab_rack/example_qblox_rack.py`, 1 µT RMS stray
field, 0.03 Ω/m coax braid:

- **The dominant loop runs through the cryostat**: rack PE → wall socket →
  building PE → cryostat socket → cryostat → coax shields → rack (about 7 m²).
  At 50 Hz, with the field along its worst axis, the loop carries 17.8 mA in
  the PE cords. The generator coax (single cables, longest unshared run) carry
  up to 0.9 mA each, about 120 µV series noise. The 8-line cluster bundles
  share their part of the current.
- **Removing the cryostat connection** cuts the worst coax noise from 120 µV
  to 32 µV (then on a generator USB shield). USB isolators, STP versus UTP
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
| Mains fault inside an instrument (230 V) | fault current must be prescribed | the `feature/lv-fault-loop` branch adds `solve_fault_loop` |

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
