# explorations/lab_rack/example_qblox_rack.py
# ruff: noqa: T201  -- a script whose output is its printed tables
"""
Scenarios for the rack of the exploration, printed as tables.

Run from the repository root:

    poetry run python explorations/lab_rack/example_qblox_rack.py
    poetry run python explorations/lab_rack/example_qblox_rack.py --figures DIR

Every input is a placeholder (field strengths, cable data, routes); the
output shows how the model ranks loops and wiring choices, not measured
values.
"""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import rack_model as rm  # noqa: E402

B_RMS = 1e-6  # 1 uT RMS stray field -- measure the lab before trusting any number


def worst_axis(rack, f):
    """Largest fridge-bundle noise voltage over the three field axes."""
    best = None
    for axis, b in (("x", (B_RMS, 0, 0)), ("y", (0, B_RMS, 0)), ("z", (0, 0, B_RMS))):
        sol = rm.solve(rack, f, [rm.UniformField(b)])
        rows = [r for r in sol.table() if r["V_series_noise_uV"] is not None]
        top = max(rows, key=lambda r: r["V_series_noise_uV"])
        if best is None or top["V_series_noise_uV"] > best[1]["V_series_noise_uV"]:
            best = (axis, top, sol)
    return best


def show(rows, keys=("conductor", "count", "I_per_cable_mA", "V_series_noise_uV"), n=4):
    """Print the ``n`` ground conductors and ``n`` shields with the most current."""
    ground = sorted((r for r in rows if r["V_series_noise_uV"] is None),
                    key=lambda r: -r["I_per_cable_mA"])[:n]
    shields = sorted((r for r in rows if r["V_series_noise_uV"] is not None),
                     key=lambda r: -r["I_per_cable_mA"])[:n]
    rows = ground + shields
    print("  " + " | ".join(f"{k:>18}" for k in keys))
    for r in rows:
        cells = []
        for k in keys:
            v = r[k]
            cells.append(f"{v:18.3f}" if isinstance(v, float) else f"{str(v):>18}")
        print("  " + " | ".join(cells))


def main():
    """Run scenarios A to F and print their tables."""
    base = rm.RackOptions()
    rack = rm.qblox_rack(base)
    print(f"{len(rack.nodes)} nodes, {len(rack.conductors)} conductors\n")

    print(f"A) uniform {B_RMS * 1e6:.0f} uT RMS at 50 Hz, worst axis:")
    axis, _, sol = worst_axis(rack, 50.0)
    print(f"  axis {axis}")
    show(sol.table())

    print("\nB) 1 A RMS net current in a cable along the wall (y = 1.5 m, z = 0.1 m), 50 Hz:")
    line = rm.LineCurrent((0.0, 1.5, 0.1), (1, 0, 0), 1.0)
    show(rm.solve(rack, 50.0, [line]).table())

    print("\nC) 1 mA protective-conductor current from each mains-powered chassis, 50 Hz:")
    inj = {n: 1e-3 for n in ("QBX_DC1", "QBX_DC2", "QBX_RF1", "QBX_RF2", "SERVER", "SWITCH")}
    inj["WALL_PE"] = -sum(inj.values())
    show(rm.solve(rack, 50.0, injections=inj).table())

    print("\nD) frequency dependence, uniform field along the worst axis (DC1 bundle):")
    b = {"x": (B_RMS, 0, 0), "y": (0, B_RMS, 0), "z": (0, 0, B_RMS)}[axis]
    k = next(i for i, c in enumerate(rack.conductors) if c.name == "QBX_DC1_to_fridge")
    c = rack.conductors[k]
    for f in (50.0, 500.0, 5e3, 5e4, 5e5):
        i = abs(rm.solve(rack, f, [rm.UniformField(b)]).current[k]) / c.count
        print(f"  {f:>9.0f} Hz: {1e3 * i:8.3f} mA per cable")

    print("\nE) wiring variants, worst-axis 50 Hz noise on the worst coax (uV):")
    variants = {
        "baseline": base,
        "no cryostat connection": replace(base, fridge=False),
        "USB isolators on generators": replace(base, windfreak_usb_to_server=False),
        "no rack-ear bond (painted)": replace(base, rack_ear_bond_ohm=None),
        "STP Ethernet": replace(base, ethernet="stp"),
        "generators earthed via PE": replace(base, windfreak_pe=True),
    }
    for label, opt in variants.items():
        _, top, _ = worst_axis(rm.qblox_rack(opt), 50.0)
        print(f"  {label:<30} {top['V_series_noise_uV']:9.3f}  ({top['conductor']})")

    mains_faults(base, "baseline")
    mains_faults(replace(base, fridge_coax=False), "cryostat signals isolated (PE only)")
    mains_faults(replace(base, rack_ear_bond_ohm=None), "no rack-ear bond (painted)")


MAINS = ("QBX_DC1", "QBX_DC2", "QBX_RF1", "QBX_RF2", "SERVER", "SWITCH")
I_A = 80.0  # B16 MCB: 5 x In, the top of the instantaneous range of IEC 60898-1 type B
K_CU = 115.0  # adiabatic k, Cu with PVC insulation (IEC 60364-5-54) -- check the cable's


def mains_faults(opt, label):
    """Scenario F: a line-to-chassis fault in every mains-powered instrument."""
    import groundinsight as gi

    rack = rm.qblox_rack(opt)
    print(f"\nF) 230 V line-to-chassis fault, {label}; Ze = {rm.MainsSupply().z_ext_ohm} Ohm:")
    head = ("fault in", "I_F A", "|Zs| Ohm", "B16 ok", "rack-MET V",
            "chassis-rack V", "rack-cryo V", "worst shield", "I A", "I2t@0.1s", "limit A2s")
    print("  " + " | ".join(f"{h:>14}" for h in head))
    for chassis in MAINS:
        m = rm.mains_fault(rack, chassis)
        ok = gi.check_automatic_disconnection(m.loop, i_a=I_A, frequency=50.0).passed
        name, amps = max(m.shield_a.items(), key=lambda kv: kv[1])
        cond = next(c for c in rack.conductors if c.name == name)
        s_eq = rm.RHO_CU / cond.r_per_m * 1e6  # braid as copper of equal resistance, mm2
        cells = [chassis, f"{m.i_fault_a:.0f}", f"{abs(m.z_loop_ohm):.3f}", str(ok),
                 f"{m.touch('RACK', 'DB'):.1f}", f"{m.touch(chassis, 'RACK'):.2f}",
                 f"{m.touch('RACK', 'FRIDGE'):.2f}", name, f"{amps:.1f}",
                 f"{amps**2 * 0.1:.0f}", f"{(K_CU * s_eq) ** 2:.0f}"]
        print("  " + " | ".join(f"{c:>14}" for c in cells))


def save_figures(directory: str) -> None:
    """Write the wiring diagram and the 3D layouts as PNG files to ``directory``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    rack = rm.qblox_rack()
    supply = rm.MainsSupply()
    fault = rm.mains_fault(rack, "QBX_DC1", supply)
    field = rm.UniformField((0, B_RMS, 0))
    figures = {
        "circuit_resistances.png": lambda: rack.draw_grounding_circuit(supply=supply),
        "circuit_mains_fault_QBX_DC1.png": lambda: rack.draw_grounding_circuit(
            currents=fault.currents(), supply=supply),
        "layout_room.png": lambda: rack.draw_lab_layout(
            supply=supply, fields=[field, rm.LineCurrent((0.0, 1.5, 0.1), (1, 0, 0), 1.0)]),
        "layout_rack_field_currents.png": lambda: rack.draw_lab_layout(
            region="rack", currents=rm.solve(rack, 50.0, [field]).currents()),
    }
    for name, draw in figures.items():
        ax = draw()
        ax.figure.savefig(out / name, dpi=120, bbox_inches="tight")
        plt.close(ax.figure)
        print(f"wrote {out / name}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--figures":
        save_figures(sys.argv[2])
    else:
        main()
