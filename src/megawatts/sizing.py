"""Size an orbital AI data centre from the computing power it must deliver.

Formula (Turyshev 2026, Sec. VI, Eq. 41, and Sec. IX G, Eqs. 91-93)::

    m_kW  = 1000 alpha / (eta SP_PV) * F_ecl / f_EOL,PV
          + 1000 alpha t_ecl / (e_b rho_DoD f_EOL,bat)
          + 1000 alpha sigma_rad / (eps eta_view sigma T^4 - q_env)
          + m_kW,fixed
    A_PV  = alpha P / (eta q_PV) * F_ecl / f_EOL,PV
    A_rad = alpha P / (eps eta_view sigma T^4 - q_env)
    F_ecl = 1 + (1 - f_sun) / (f_sun eta_b)                    (Sec. IV A, Eq. 15)

``m_kW`` is the mass per kW of computing, ``P`` the computing power in W, ``A_PV``
the solar array area and ``A_rad`` the radiating area, both in m². ``alpha`` is
total power over computing power and ``F_ecl`` the extra solar power that recharges
the batteries after each eclipse.

Radiator panels
---------------
A radiator panel sheds heat from both faces, so a panel is half the radiating area
(ours). Sunlit area is the solar arrays plus the radiator panels, because Boley,
Lawler and Rein (2026, Sec. 2.3) count panels and radiators together.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

from megawatts.constants import STEFAN_BOLTZMANN_W_M2_K4
from megawatts.errors import UnphysicalResultError

# Inputs that are shares or efficiencies, so must lie in (0, 1].
FRACTIONS = frozenset(
    {
        "pmad_eff",
        "sunlit",
        "battery_eff",
        "pv_eol",
        "depth_of_discharge",
        "battery_eol",
        "rad_emissivity",
        "rad_view",
    }
)
# Inputs that may be zero: no eclipse, no absorbed heat, nothing beyond the physics.
MAY_BE_ZERO = frozenset({"eclipse_h", "env_flux_w_per_m2", "fixed_kg_per_kw"})


@dataclass(frozen=True)
class Design:
    """One set of design choices. Defaults: JPL's base case (Turyshev 2026, Table X).

    Attributes:
        overhead: Total power divided by computing power (alpha).
        pmad_eff: Power electronics efficiency (eta_PMAD).
        pv_w_per_kg: Solar array power per kg (SP_PV).
        pv_w_per_m2: Solar array power per m² (q_PV).
        sunlit: Sunlit fraction of each orbit (f_sun).
        battery_eff: Battery round-trip efficiency (eta_b).
        pv_eol: Solar power left at end of life (f_EOL,PV).
        eclipse_h: Hours in Earth's shadow per orbit (t_ecl).
        battery_wh_per_kg: Battery energy per kg (e_b).
        depth_of_discharge: Share of the battery that may be used (rho_DoD).
        battery_eol: Battery capacity left at end of life (f_EOL,bat).
        rad_kg_per_m2: Radiator mass per m² of radiating area (sigma_rad).
        rad_emissivity: Radiator emissivity (eps).
        rad_view: Radiator view factor to cold space (eta_view).
        rad_temp_k: Radiator temperature (T).
        env_flux_w_per_m2: Heat the radiator absorbs from the Sun and Earth (q_env).
        fixed_kg_per_kw: Everything else: structure, electronics, propulsion.
    """

    overhead: float = 1.25
    pmad_eff: float = 0.92
    pv_w_per_kg: float = 100.0
    pv_w_per_m2: float = 300.0
    sunlit: float = 0.95
    battery_eff: float = 0.90
    pv_eol: float = 0.85
    eclipse_h: float = 0.0
    battery_wh_per_kg: float = 200.0
    depth_of_discharge: float = 0.80
    battery_eol: float = 0.80
    rad_kg_per_m2: float = 5.0
    rad_emissivity: float = 0.90
    rad_view: float = 0.85
    rad_temp_k: float = 350.0
    env_flux_w_per_m2: float = 150.0
    fixed_kg_per_kw: float = 0.0

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name in FRACTIONS and not 0 < value <= 1:
                raise ValueError(f"{field.name} must be in (0, 1], got {value}")
            if field.name in MAY_BE_ZERO and value < 0:
                raise ValueError(f"{field.name} must not be negative, got {value}")
            if field.name not in FRACTIONS | MAY_BE_ZERO and value <= 0:
                raise ValueError(f"{field.name} must be positive, got {value}")


def eclipse_penalty(design: Design) -> float:
    """Extra solar power needed to recharge the batteries after each eclipse.

    Args:
        design: The design choices.

    Returns:
        ``F_ecl`` of Turyshev (2026), Eq. 15: 1 with no eclipse, more otherwise.
    """
    return 1 + (1 - design.sunlit) / (design.sunlit * design.battery_eff)


def radiator_net_flux(design: Design) -> float:
    """Heat that one square metre of radiating area sheds into space.

    Args:
        design: The design choices.

    Returns:
        Emitted minus absorbed heat, in W/m².

    Raises:
        UnphysicalResultError: If the radiator absorbs at least as much as it emits.
    """
    emitted = (
        design.rad_emissivity
        * design.rad_view
        * STEFAN_BOLTZMANN_W_M2_K4
        * design.rad_temp_k**4
    )
    net = emitted - design.env_flux_w_per_m2
    if net <= 0:
        raise UnphysicalResultError(
            f"radiator absorbs {design.env_flux_w_per_m2} W/m² but emits only "
            f"{emitted:.1f} W/m²"
        )
    return net


def mass_per_kw(design: Design) -> dict[str, float]:
    """Mass per kW of computing, split by part (Turyshev 2026, Eq. 41).

    Args:
        design: The design choices.

    Returns:
        kg per kW for ``solar``, ``battery``, ``radiator``, ``fixed`` and ``total``.

    Raises:
        UnphysicalResultError: If the radiator cannot shed any heat.
    """
    penalty = eclipse_penalty(design)
    solar = (
        1000
        * design.overhead
        / (design.pmad_eff * design.pv_w_per_kg)
        * penalty
        / design.pv_eol
    )
    usable_wh_per_kg = (
        design.battery_wh_per_kg * design.depth_of_discharge * design.battery_eol
    )
    battery = 1000 * design.overhead * design.eclipse_h / usable_wh_per_kg
    radiator = 1000 * design.overhead * design.rad_kg_per_m2 / radiator_net_flux(design)
    total = solar + battery + radiator + design.fixed_kg_per_kw
    return {
        "solar": solar,
        "battery": battery,
        "radiator": radiator,
        "fixed": design.fixed_kg_per_kw,
        "total": total,
    }


def areas_m2(computing_power_w: float, design: Design) -> dict[str, float]:
    """Solar array area and radiating area (Turyshev 2026, Eqs. 91 and 93).

    Args:
        computing_power_w: Computing power the satellite delivers, in W.
        design: The design choices.

    Returns:
        Areas in m² for ``solar`` (the area at launch, sized so that the aged
        array still delivers enough power, Eq. 91) and ``radiator``.

    Raises:
        ValueError: If the computing power is not positive.
        UnphysicalResultError: If the radiator cannot shed any heat.
    """
    if computing_power_w <= 0:
        raise ValueError(f"computing power must be positive, got {computing_power_w}")
    total_power = design.overhead * computing_power_w
    solar = (
        total_power
        / (design.pmad_eff * design.pv_w_per_m2)
        * eclipse_penalty(design)
        / design.pv_eol
    )
    radiator = total_power / radiator_net_flux(design)
    return {"solar": solar, "radiator": radiator}


def reflective_area_m2(computing_power_w: float, design: Design) -> float:
    """Sunlit area: the solar arrays plus the radiator panels (see "Radiator panels").

    Args:
        computing_power_w: Computing power the satellite delivers, in W.
        design: The design choices.

    Returns:
        Area in m².
    """
    areas = areas_m2(computing_power_w, design)
    return areas["solar"] + areas["radiator"] / 2


def with_changes(design: Design, **changes: float) -> Design:
    """Copy of a design with some inputs changed.

    Args:
        design: The design to copy.
        **changes: New values, by ``Design`` field name.

    Returns:
        A new ``Design``; the original is unchanged.

    Raises:
        TypeError: If a name is not a ``Design`` field.
        ValueError: If a new value is out of range.
    """
    return replace(design, **changes)
