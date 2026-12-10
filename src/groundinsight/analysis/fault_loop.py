# analysis/fault_loop.py

r"""
Fault-loop solve for low-voltage installations (U0 <= 1 kV AC).

Why a separate solve
--------------------
The stationary solver takes the fault current as an input. That is the
planning practice of EN 50522 for installations above 1 kV: the earth-fault
current follows from the neutral treatment and the source impedance of the
upstream network, and hardly depends on the earthing system being studied.

In a low-voltage installation the opposite holds. In a TN system the fault
current of a line-to-PE fault returns through the protective conductor of the
very cable that feeds the fault, so the loop impedance ``Z_s`` of
IEC 60364-4-41 -- transformer, line conductor, PE conductor, and the earthing
system in parallel with the PE -- is mostly made of the elements the network
models. In a TT system it is dominated by the two earth electrodes. Either way
the fault current is a *result* of the earthing network, not an input, and
prescribing it decouples the two.

The existing Thévenin source (:func:`groundinsight.create_voltage_source`)
does not close that loop either: it puts ``Z_src`` between the supply and the
fault bus, leaves out the drop along the phase conductor, and drives the
mutual coupling with its Norton current (warning ``THEVENIN_COUPLING``).

The method
----------
The network equations are linear in the supply current. One solve with a
unit current at the supply bus gives, per frequency, the phase current
``p_k`` and the shield (PE) current ``s_k`` of every branch per ampere, and
the earth-side potentials ``u`` per ampere. Kirchhoff's voltage law around
the fault loop -- EMF at the supply, transformer, phase conductors, fault
resistance, earthing node of the fault bus, PE / soil back to the star point
-- then gives the loop impedance per ampere,

.. math::

    Z_s = Z_\text{src} + R_F
        + \sum_k p_k \left( Z_{pp,k}\, p_k + Z_{m,k}\, s_k \right)
        + \left(u_S - u_F\right),

where ``u`` is in the package's earth-side frame (``u_pkg = -u_phys``, see
*Conventions and units*) and ``Z_pp = Z_red + Z_m^2 / Z_s`` recovers the
phase-earth loop impedance from the reduced value that
``BranchType.phase_impedance_formula`` declares. The sum over branches is
Tellegen's form of the phase-conductor voltage drop: it needs no path and is
the same for every route of a radial feeder or a mesh whose branches share
one ratio ``Z_m / Z_s``. The fault current is ``I_F = U_0 / Z_s``, and one
more solve with ``I_F`` as the supply current gives every result of the
package -- EPR, PE currents, electrode currents -- for that loop.

Against the fully coupled multi-conductor model of the test suite
(``tests/_reference_mna.py``) the radial case agrees to rounding; see
``tests/test_fault_loop.py``.

Scope
-----
* One supply: the star point of the feeding transformer (or the origin of
  the installation), with EMF ``U_0`` (line to earth, RMS) and internal
  impedance ``Z_src``. Every other source of the network is ignored.
* The faulted line conductor only; the other line conductors and the neutral
  carry no current in the model. In a TN-C section the PEN is the grounding
  conductor; its load current is not represented.
* In a mesh whose routes differ in ``Z_m / Z_s`` the one-way phase split of
  :doc:`/explanation/phase-currents` applies, and ``Z_s`` is the
  power-weighted mean of the route drops instead of an exact value.
* IT systems: the first-fault current is set by the capacitances of the
  installation to earth, which the network does not hold. Not supported.
"""

from __future__ import annotations

import copy
import math
import warnings
from typing import Dict, List, Literal, Optional, Union

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict

from groundinsight.models.core_models import BranchType, BusType, Network, Result
from groundinsight.network_operations import (
    create_branch,
    create_bus,
    create_fault,
    create_network,
    create_source,
    run_fault,
)

__all__ = [
    "line_pe_cable_type",
    "FaultLoopResult",
    "DisconnectionCheck",
    "solve_fault_loop",
    "check_automatic_disconnection",
]

#: Name of the supply source that the solve puts into its working copy.
SUPPLY_SOURCE_NAME = "fault_loop_supply"

PhasorSpec = Union[float, complex, Dict[float, complex]]


class FaultLoopResult(BaseModel):
    """
    The fault loop of a low-voltage installation, closed through the network.

    Built by :func:`solve_fault_loop`.

    Attributes
    ----------
    fault : str
        Name of the fault that was solved.
    supply_bus : str
        Bus of the supply (transformer star point).
    frequencies : list of float
        The frequencies of the solve, those of the network.
    u0 : dict of float to complex
        Line-to-earth EMF of the supply per frequency, RMS, in V.
    z_loop : dict of float to complex
        Fault-loop impedance ``Z_s`` per frequency, in Ohm.
    i_fault : dict of float to complex
        Prospective fault current ``U_0 / Z_s`` per frequency, RMS, in A.
    epr_fault_bus : dict of float to complex
        Potential of the earthing node of the fault bus against remote earth,
        per frequency, in V, in the physical frame -- the prospective touch
        voltage to remote earth of the exposed-conductive-part at fault.
    network : Network
        A copy of the input network whose only source is the supply, with
        ``I_F`` as its current and the result stored under ``fault``:
        ``network.res_buses(fault)`` and friends tabulate it.
    result : Result
        The result of that solve.

    Examples
    --------
    >>> import groundinsight as gi
    >>> loop = gi.analysis.fault_loop.example_loop()
    >>> round(abs(loop.z_loop[50.0]), 3), round(abs(loop.epr_fault_bus[50.0]), 1)
    (0.538, 109.6)
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    fault: str
    supply_bus: str
    frequencies: List[float]
    u0: Dict[float, complex]
    z_loop: Dict[float, complex]
    i_fault: Dict[float, complex]
    epr_fault_bus: Dict[float, complex]
    network: Network
    result: Result

    def to_frame(self) -> pl.DataFrame:
        """
        The loop quantities, one row per frequency.

        Returns
        -------
        polars.DataFrame
            Columns ``frequency_Hz``, ``Z_loop_ohm`` (magnitude),
            ``R_loop_ohm``, ``X_loop_ohm``, ``I_F_A`` (magnitude) and
            ``U_EPR_fault_V`` (magnitude).

        Examples
        --------
        >>> import groundinsight as gi
        >>> loop = gi.analysis.fault_loop.example_loop()
        >>> loop.to_frame().columns[:3]
        ['frequency_Hz', 'Z_loop_ohm', 'R_loop_ohm']
        """
        f = self.frequencies
        return pl.DataFrame(
            {
                "frequency_Hz": f,
                "Z_loop_ohm": [abs(self.z_loop[x]) for x in f],
                "R_loop_ohm": [self.z_loop[x].real for x in f],
                "X_loop_ohm": [self.z_loop[x].imag for x in f],
                "I_F_A": [abs(self.i_fault[x]) for x in f],
                "U_EPR_fault_V": [abs(self.epr_fault_bus[x]) for x in f],
            }
        )


class DisconnectionCheck(BaseModel):
    """
    The inequality of IEC 60364-4-41 for automatic disconnection, evaluated.

    Built by :func:`check_automatic_disconnection`.

    Attributes
    ----------
    system : {'TN', 'TT'}
        Earthing system the condition belongs to.
    frequency : float
        Frequency the check is made at, in Hz.
    i_a : float
        Current that operates the protective device within the required
        disconnection time, in A -- supplied by the caller.
    i_fault : float
        Prospective fault current ``|U_0 / Z_s|``, in A.
    value : float
        Left-hand side of the condition: ``|Z_s| * I_a`` in V for TN,
        ``R_A * I_a`` in V for TT.
    limit : float
        Right-hand side: ``|U_0|`` for TN, ``U_L`` for TT, in V.
    passed : bool
        Whether ``value <= limit`` (and, for TT, ``i_fault >= i_a``).

    Examples
    --------
    >>> import groundinsight as gi
    >>> loop = gi.analysis.fault_loop.example_loop()
    >>> check = gi.check_automatic_disconnection(loop, i_a=0.03, system="TT")
    >>> check.system, check.limit, check.passed
    ('TT', 50.0, True)
    """

    system: Literal["TN", "TT"]
    frequency: float
    i_a: float
    i_fault: float
    value: float
    limit: float
    passed: bool


def _per_frequency(
    value: PhasorSpec, frequencies: List[float], what: str, broadcast: bool = False
) -> Dict[float, complex]:
    """Spread a scalar over the frequencies, or check a per-frequency table."""
    if isinstance(value, dict):
        table = {float(f): complex(v) for f, v in value.items()}
        missing = [f for f in frequencies if f not in table]
        if missing:
            raise ValueError(
                f"{what} has no value at {missing} Hz; give one per network "
                f"frequency {frequencies}."
            )
        return {f: table[f] for f in frequencies}
    if len(frequencies) != 1 and not broadcast:
        raise ValueError(
            f"{what} is a single number but the network has the frequencies "
            f"{frequencies}; give a dict with one phasor per frequency (an EMF "
            "of the fundamental is not an EMF at its harmonics)."
        )
    return {f: complex(value) for f in frequencies}


def _as_complex(table, frequency: float) -> Optional[complex]:
    """The stored impedance of an element at ``frequency``, or ``None``."""
    if table is None or frequency not in table:
        return None
    value = table[frequency]
    return complex(value.real, value.imag)


def _phase_earth_impedance(branch, frequency: float) -> complex:
    """``Z_pp`` of a branch from its declared reduced phase impedance."""
    z_red = _as_complex(branch.phase_impedance, frequency)
    if z_red is None or not np.isfinite(z_red):
        raise ValueError(
            f"Branch '{branch.name}' carries fault current but declares no "
            f"finite phase impedance at {frequency} Hz. The fault loop needs "
            "BranchType.phase_impedance_formula (the reduced phase-earth loop "
            "impedance Z_red; see 'Phase currents in rings and meshes')."
        )
    z_s = _as_complex(branch.self_impedance, frequency)
    if not branch.type.grounding_conductor or z_s is None or not np.isfinite(z_s):
        return z_red
    z_m = _as_complex(branch.mutual_impedance, frequency) or 0j
    return z_red + z_m * z_m / z_s


def _working_copy(network: Network, supply_bus: str, currents: Dict[float, complex]) -> Network:
    """A deep copy of ``network`` whose only source is the supply."""
    work = copy.deepcopy(network)
    for name in list(work.sources):
        work.remove_source(name)
    create_source(
        name=SUPPLY_SOURCE_NAME, bus=supply_bus, values=dict(currents), network=work
    )
    return work


def _loop_impedance(work: Network, fault: str, frequency: float, supply_bus: str) -> complex:
    """``Z_s - Z_src - R_F`` per ampere of supply current, from a solved copy."""
    phase = work.electrical_network.phase_currents.get(frequency, {})
    result = work.results[fault]
    shield = {r.name: _as_complex(r.i_s_freq, frequency) or 0j for r in result.branches}
    potential = {r.name: _as_complex(r.uepr_freq, frequency) or 0j for r in result.buses}
    drop = 0j
    for name, p_k in phase.items():
        if p_k == 0:
            continue
        branch = work.branches[name]
        z_m = _as_complex(branch.mutual_impedance, frequency) or 0j
        drop += p_k * (_phase_earth_impedance(branch, frequency) * p_k + z_m * shield[name])
    fault_bus = work.faults[fault].bus
    return drop + potential[supply_bus] - potential[fault_bus]


def _check_inputs(network: Network, fault: str, supply_bus: str) -> None:
    """Reject a fault or supply bus the solve cannot use."""
    if fault not in network.faults:
        raise ValueError(f"Fault '{fault}' is not in network '{network.name}'.")
    if supply_bus not in network.buses:
        raise ValueError(f"Supply bus '{supply_bus}' is not in network '{network.name}'.")
    if network.faults[fault].bus == supply_bus:
        raise ValueError(
            f"The supply bus '{supply_bus}' is the fault bus: the loop is then "
            "Z_src + R_F alone and needs no network solve."
        )


def solve_fault_loop(
    network: Network,
    fault: str,
    supply_bus: str,
    u0: PhasorSpec,
    z_src: PhasorSpec = 0.0,
    *,
    r_fault: float = 0.0,
) -> FaultLoopResult:
    r"""
    Solve a line-to-PE fault of a low-voltage installation with its own loop.

    The fault current follows from the supply EMF and the loop impedance the
    network forms, instead of being prescribed (see the module docstring).
    The input network is not modified.

    Parameters
    ----------
    network : Network
        The installation: buses for the transformer star point, the
        distribution boards and the exposed-conductive-parts, branches for the
        cables with their PE as grounding conductor. Every branch that carries
        fault current needs ``BranchType.phase_impedance_formula``. Its
        sources are ignored.
    fault : str
        Name of the fault (the exposed-conductive-part the line touches).
    supply_bus : str
        Bus of the transformer star point / origin of the installation.
    u0 : float, complex or dict of float to complex
        Line-to-earth EMF ``U_0`` of the supply, RMS, in V -- 230 V for a
        230/400 V system. A scalar is accepted for a single-frequency network.
    z_src : float, complex or dict of float to complex, optional
        Internal impedance of the supply (transformer and upstream network)
        in the line-to-earth loop, in Ohm. A scalar applies at every
        frequency; give a table for an inductive source and harmonics.
        Defaults to 0.
    r_fault : float, optional
        Resistance of the fault itself, in Ohm. Defaults to 0 (bolted
        fault, the case IEC 60364-4-41 assumes).

    Returns
    -------
    FaultLoopResult
        Loop impedance, fault current and EPR per frequency, and the solved
        copy of the network.

    Raises
    ------
    ValueError
        For an unknown fault or supply bus, a supply on the fault bus, an EMF
        or source impedance without a value at a network frequency, or a
        branch on the fault path without a phase impedance.
    RuntimeError
        If the loop impedance vanishes at a frequency.

    Examples
    --------
    A single 50 m cable whose PE returns the fault current to the star point:

    >>> import groundinsight as gi
    >>> cable = gi.line_pe_cable_type("NYM 3x2.5", 2.5, spacing_mm=5.0)
    >>> net = gi.create_network(name="lv", frequencies=[50.0])
    >>> for name, r in (("TR", 2.0), ("AP", 100.0)):
    ...     _ = gi.create_bus(name=name, network=net, type=gi.BusType(
    ...         name=name, system_type="LV", voltage_level=0.4,
    ...         impedance_formula=f"{r} + 0*rho"))
    >>> _ = gi.create_branch(name="k", type=cable, from_bus="TR", to_bus="AP",
    ...                      length=0.050, network=net)
    >>> _ = gi.create_fault(name="pe_fault", bus="AP", network=net)
    >>> loop = gi.solve_fault_loop(net, "pe_fault", "TR", u0=230.0, z_src=0.05)
    >>> round(abs(loop.i_fault[50.0]))
    311
    """
    _check_inputs(network, fault, supply_bus)
    freqs = [float(f) for f in network.frequencies]
    emf = _per_frequency(u0, freqs, "u0")
    z_supply = _per_frequency(z_src, freqs, "z_src", broadcast=True)
    unit = _working_copy(network, supply_bus, {f: 1.0 for f in freqs})
    # The final solve below raises every diagnostic of this topology again,
    # with the currents that belong to it; the unit solve stays silent.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_fault(unit, fault)
    z_loop: Dict[float, complex] = {}
    i_fault: Dict[float, complex] = {}
    for f in freqs:
        z = z_supply[f] + r_fault + _loop_impedance(unit, fault, f, supply_bus)
        if abs(z) == 0.0 or not math.isfinite(abs(z)):
            raise RuntimeError(
                f"Fault-loop impedance at {f} Hz is {z!r}; the loop of fault "
                f"'{fault}' is not closed by a finite, non-zero impedance."
            )
        z_loop[f] = z
        i_fault[f] = emf[f] / z
    work = _working_copy(network, supply_bus, i_fault)
    run_fault(work, fault)
    result = work.results[fault]
    fault_bus = work.faults[fault].bus
    fault_row = next(b for b in result.buses if b.name == fault_bus)
    # Earth-side frame to physical frame: u_phys = -u_pkg.
    epr = {f: -(_as_complex(fault_row.uepr_freq, f) or 0j) for f in freqs}
    return FaultLoopResult(
        fault=fault, supply_bus=supply_bus, frequencies=freqs, u0=emf,
        z_loop=z_loop, i_fault=i_fault, epr_fault_bus=epr,
        network=work, result=result,
    )


def check_automatic_disconnection(
    loop: FaultLoopResult,
    i_a: float,
    *,
    system: Literal["TN", "TT"] = "TN",
    u_l: float = 50.0,
    frequency: Optional[float] = None,
) -> DisconnectionCheck:
    r"""
    Evaluate the disconnection condition of IEC 60364-4-41 on a fault loop.

    * TN (411.4.4): ``Z_s * I_a <= U_0``, equivalently ``I_F >= I_a``.
    * TT (411.5.3): ``R_A * I_a <= U_L``, with ``R_A`` taken from the model as
      the EPR of the fault bus per ampere of fault current, and in addition
      ``I_F >= I_a`` so that the device operates at all.

    The function checks the inequality only. Which current ``I_a`` operates
    the protective device within the disconnection time of Table 41.1 is read
    from the device characteristic by the caller; the clause numbers and the
    conventional limit ``U_L = 50 V`` are those of IEC 60364-4-41:2005 + A1:2017
    and must be checked against the edition that applies.

    Parameters
    ----------
    loop : FaultLoopResult
        Result of :func:`solve_fault_loop`.
    i_a : float
        Operating current of the protective device for the required
        disconnection time, in A (for an RCD in TT: its ``I_Δn``).
    system : {'TN', 'TT'}, optional
        Earthing system. Defaults to ``'TN'``.
    u_l : float, optional
        Conventional touch-voltage limit for TT, in V. Defaults to 50.
    frequency : float, optional
        Frequency to check at. Defaults to the single frequency of the loop;
        required when the loop has several.

    Returns
    -------
    DisconnectionCheck
        The two sides of the condition and the verdict.

    Raises
    ------
    ValueError
        For a non-positive ``i_a``, an unknown ``system``, or a missing or
        unknown ``frequency``.

    Examples
    --------
    >>> import groundinsight as gi
    >>> loop = gi.analysis.fault_loop.example_loop()
    >>> check = gi.check_automatic_disconnection(loop, i_a=160.0)
    >>> check.passed, round(check.value, 1)
    (True, 86.0)
    """
    if not i_a > 0:
        raise ValueError(f"i_a must be a positive current, got {i_a!r}.")
    if system not in ("TN", "TT"):
        raise ValueError(f"system must be 'TN' or 'TT', got {system!r}.")
    if frequency is None:
        if len(loop.frequencies) != 1:
            raise ValueError(
                f"The loop covers {loop.frequencies} Hz; name the frequency to "
                "check at (the fundamental)."
            )
        frequency = loop.frequencies[0]
    if float(frequency) not in loop.z_loop:
        raise ValueError(f"The loop has no value at {frequency} Hz.")
    f = float(frequency)
    i_fault = abs(loop.i_fault[f])
    if system == "TN":
        value, limit = abs(loop.z_loop[f]) * i_a, abs(loop.u0[f])
        passed = value <= limit
    else:
        r_a = abs(loop.epr_fault_bus[f]) / i_fault
        value, limit = r_a * i_a, float(u_l)
        passed = value <= limit and i_fault >= i_a
    return DisconnectionCheck(
        system=system, frequency=f, i_a=float(i_a), i_fault=i_fault,
        value=value, limit=limit, passed=bool(passed),
    )


def example_loop() -> FaultLoopResult:
    """
    A 230 V TN-S final circuit, solved: the network of the documentation.

    Transformer star point ``TR`` (2 Ohm electrode) feeds a distribution
    board ``DB`` (30 Ohm) over 80 m of a 25 mm² cable, which feeds an
    appliance ``AP`` (200 Ohm, through its own contact with earth) over 30 m
    of a 2.5 mm² cable; each cable's PE has the cross-section of its line
    conductor. The types come from :func:`line_pe_cable_type` (nominal
    resistances, 100 Ohm*m soil); they illustrate, they are not data-sheet
    values.

    Returns
    -------
    FaultLoopResult
        The loop of a bolted line-to-PE fault at ``AP``, ``U_0`` = 230 V,
        ``Z_src`` = 0.01 + 0.04j Ohm.

    Examples
    --------
    >>> import groundinsight as gi
    >>> loop = gi.analysis.fault_loop.example_loop()
    >>> loop.supply_bus, loop.fault
    ('TR', 'pe_fault')
    """
    net = create_network(name="lv_final_circuit", frequencies=[50.0])
    for name, r in (("TR", 2.0), ("DB", 30.0), ("AP", 200.0)):
        create_bus(
            name=name, network=net,
            type=BusType(name=name, system_type="LV", voltage_level=0.4,
                         impedance_formula=f"{r} + 0*rho"),
        )
    supply = line_pe_cable_type("NYY_25", 25.0, spacing_mm=12.0)
    final = line_pe_cable_type("NYM_2.5", 2.5, spacing_mm=5.0)
    create_branch(name="k_sup", type=supply, from_bus="TR", to_bus="DB", length=0.080, network=net)
    create_branch(name="k_fin", type=final, from_bus="DB", to_bus="AP", length=0.030, network=net)
    create_fault(name="pe_fault", bus="AP", network=net)
    return solve_fault_loop(net, "pe_fault", "TR", u0=230.0, z_src=0.01 + 0.04j)


#: Resistivity at 20 degC in Ohm*mm2/m (IEC 60028 annealed copper; aluminium).
CONDUCTOR_RESISTIVITY = {"Cu": 0.017241, "Al": 0.028264}


def _carson_self(r_per_km: float, gmr_m: float) -> str:
    """Carson self impedance per km with earth return, as a formula in f, rho."""
    return f"({r_per_km!r} + pi**2*1e-4*f + j*4*pi*1e-4*f*log(658*sqrt(rho/f)/{gmr_m!r}))"


def _cable_data(line_mm2, pe_mm2, spacing_mm, material, r_line, r_pe):
    """Validate the cable inputs; return conductor radii (mm) and Ohm/km."""
    if material not in CONDUCTOR_RESISTIVITY:
        raise ValueError(f"material must be one of {sorted(CONDUCTOR_RESISTIVITY)}, got {material!r}.")
    for label, value in (("line_mm2", line_mm2), ("pe_mm2", pe_mm2), ("spacing_mm", spacing_mm)):
        if not value > 0:
            raise ValueError(f"{label} must be positive, got {value!r}.")
    radius = {k: math.sqrt(a / math.pi) for k, a in (("L", line_mm2), ("PE", pe_mm2))}
    if spacing_mm <= radius["L"] + radius["PE"]:
        raise ValueError(
            f"spacing_mm={spacing_mm} does not exceed the sum of the conductor radii "
            f"({radius['L'] + radius['PE']:.3g} mm): the conductors would overlap."
        )
    rho_c = CONDUCTOR_RESISTIVITY[material]
    r_l = 1e3 * rho_c / line_mm2 if r_line is None else r_line
    r_p = 1e3 * rho_c / pe_mm2 if r_pe is None else r_pe
    if not (r_l > 0 and r_p > 0):
        raise ValueError("Conductor resistances must be positive.")
    return radius, r_l, r_p


def line_pe_cable_type(
    name: str,
    line_mm2: float,
    pe_mm2: Optional[float] = None,
    *,
    spacing_mm: float,
    material: Literal["Cu", "Al"] = "Cu",
    r_line_ohm_per_km: Optional[float] = None,
    r_pe_ohm_per_km: Optional[float] = None,
    description: Optional[str] = None,
) -> BranchType:
    r"""
    Branch type of a low-voltage cable or mains cord: line conductor plus PE.

    The PE is the grounding conductor, the line conductor the phase. Per km,
    with Carson's earth return (depth ``658 sqrt(rho/f)`` m, as in
    *Bus and branch types from data sheets*),

    .. math::

        Z_{pp}' = R_L' + \pi^2 10^{-4} f + j\,4\pi 10^{-4} f
                  \ln\frac{D_E}{\mathrm{GMR}_L}, \quad
        Z_{ss}' = R_{PE}' + \ldots\ln\frac{D_E}{\mathrm{GMR}_{PE}}, \quad
        Z_m' = \pi^2 10^{-4} f + j\,4\pi 10^{-4} f \ln\frac{D_E}{d},

    and ``phase_impedance_formula`` is ``Z_red = Z_pp - Z_m^2 / Z_ss``, the
    value :func:`solve_fault_loop` needs. The metallic line-PE loop
    ``Z_pp + Z_ss - 2 Z_m = R_L' + R_PE' + j 4 pi 1e-4 f ln(d^2 / (GMR_L GMR_PE))``
    does not depend on the soil. The formulas are in ``f``, ``rho`` and ``l``
    (km) and hold at every frequency of the network, 0 Hz as a limit.

    Parameters
    ----------
    name : str
        Name of the type.
    line_mm2 : float
        Cross-section of the line conductor, in mm².
    pe_mm2 : float, optional
        Cross-section of the PE conductor, in mm². Defaults to ``line_mm2``.
    spacing_mm : float
        Centre distance between line and PE conductor, in mm.
    material : {'Cu', 'Al'}, optional
        Conductor material for the default resistances. Defaults to ``'Cu'``.
    r_line_ohm_per_km, r_pe_ohm_per_km : float, optional
        Conductor resistances in Ohm/km, overriding the value from
        resistivity and nominal cross-section. Give the maximum resistance of
        IEC 60228 at the conductor temperature of the check for a verification:
        the default is the nominal 20 degC value, which is *lower* and gives a
        higher, unconservative fault current.
    description : str, optional
        Description of the type.

    Returns
    -------
    BranchType
        A type with ``grounding_conductor=True`` and self, mutual and phase
        impedance formulas.

    Raises
    ------
    ValueError
        For a non-positive cross-section, spacing or resistance, or a spacing
        that does not exceed the sum of the two conductor radii.

    Notes
    -----
    The geometric mean radius is that of a solid round conductor,
    ``r e^{-1/4}``. Stranded conductors have a slightly smaller one; the
    loop reactance of a cord is a few per cent of its resistance, so the
    difference rarely matters at 50 Hz.

    Examples
    --------
    >>> import groundinsight as gi
    >>> cord = gi.line_pe_cable_type("H05VV-F 3G1.0", 1.0, spacing_mm=2.6)
    >>> cord.grounding_conductor, "log" in cord.phase_impedance_formula
    (True, True)
    """
    pe_mm2 = line_mm2 if pe_mm2 is None else pe_mm2
    radius, r_l, r_pe = _cable_data(
        line_mm2, pe_mm2, spacing_mm, material, r_line_ohm_per_km, r_pe_ohm_per_km
    )
    gmr = {k: 1e-3 * r * math.exp(-0.25) for k, r in radius.items()}
    z_pp = _carson_self(r_l, gmr["L"])
    z_ss = _carson_self(r_pe, gmr["PE"])
    z_m = _carson_self(0.0, 1e-3 * spacing_mm)
    return BranchType(
        name=name,
        description=description,
        grounding_conductor=True,
        self_impedance_formula=f"{z_ss}*l",
        mutual_impedance_formula=f"{z_m}*l",
        phase_impedance_formula=f"({z_pp} - {z_m}**2/{z_ss})*l",
    )
