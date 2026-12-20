"""Brightness of a satellite seen as a Lambertian sphere.

Formula (Boley, Lawler and Rein 2026, Sec. 2.4, Eq. 2)::

    V = -26.77 - 2.5 log10[ 2 zeta / (3 pi^2) ((pi - phi) cos(phi) + sin(phi)) ]
        + 5 log10(R) + k X

``zeta`` is the sunlit cross-section times the albedo, in m², ``phi`` the phase
angle, ``R`` the range in m, ``k`` the extinction per airmass and ``X`` the
airmass, here 1 / cos(zenith angle). IAU limit (IAU CPS 2024, as quoted in Boley et
al. 2026, Sec. 1): V > 7 up to 550 km and V > 7 + 2.5 log10(h / 550 km) above.

Viewing geometry
----------------
Every brightness on the poster is for a satellite straight overhead (X = 1) with
the Sun on the observer's horizon (phase 90 degrees). A sunlit satellite 600 km
overhead in a dark sky has a phase angle of 66-72 degrees, which looks brighter, so
this choice errs faint. It is a reference value, not a forecast: real panels can be
fainter, or flash brighter in glints.
"""

from __future__ import annotations

import numpy as np

from megawatts.constants import (
    ALBEDO,
    EXTINCTION_MAG_PER_AIRMASS,
    IAU_ALTITUDE_KM,
    IAU_MAG,
    PHASE_DEG,
    SUN_MAGNITUDE,
)


def magnitude(
    area_m2: np.ndarray | float,
    *,
    range_km: np.ndarray | float,
    albedo: float = ALBEDO,
    phase_deg: float = PHASE_DEG,
    zenith_deg: float = 0.0,
    extinction: float = EXTINCTION_MAG_PER_AIRMASS,
) -> np.ndarray:
    """Apparent V magnitude of a sunlit Lambertian sphere (Boley et al. 2026, Eq. 2).

    Args:
        area_m2: Sunlit cross-section, in m².
        range_km: Distance from the observer, in km.
        albedo: Share of sunlight reflected.
        phase_deg: Angle between the Sun and the observer, seen from the satellite.
        zenith_deg: Angle of the satellite from straight overhead.
        extinction: Magnitudes lost per airmass.

    Returns:
        V magnitude, shaped like the broadcast of ``area_m2`` and ``range_km``.

    Raises:
        ValueError: If an area or range is not positive, or the angles are out of
            range.
    """
    area = np.asarray(area_m2, dtype=float)
    distance_km = np.asarray(range_km, dtype=float)
    if np.any(area <= 0) or np.any(distance_km <= 0):
        raise ValueError("area and range must be positive")
    if not 0 <= phase_deg < 180 or not 0 <= zenith_deg < 90:
        raise ValueError("phase must be in [0, 180) and zenith in [0, 90) degrees")
    phase_rad = np.radians(phase_deg)
    zeta = area * albedo
    phase_term = (
        2
        * zeta
        / (3 * np.pi**2)
        * ((np.pi - phase_rad) * np.cos(phase_rad) + np.sin(phase_rad))
    )
    airmass = 1 / np.cos(np.radians(zenith_deg))
    distance_m = distance_km * 1e3
    return (
        SUN_MAGNITUDE
        - 2.5 * np.log10(phase_term)
        + 5 * np.log10(distance_m)
        + extinction * airmass
    )


def iau_limit(altitude_km: np.ndarray | float) -> np.ndarray:
    """Faintest V magnitude the IAU recommends at an altitude.

    Args:
        altitude_km: Satellite altitude, in km.

    Returns:
        7 up to 550 km, and 7 + 2.5 log10(h / 550 km) higher up.
    """
    altitude = np.asarray(altitude_km, dtype=float)
    return np.where(
        altitude <= IAU_ALTITUDE_KM,
        IAU_MAG,
        IAU_MAG + 2.5 * np.log10(altitude / IAU_ALTITUDE_KM),
    )


def dimming_factor(
    satellite_mag: np.ndarray | float, limit: np.ndarray | float
) -> np.ndarray:
    """How many times fainter a satellite must become to meet a limit.

    Args:
        satellite_mag: The satellite's V magnitude.
        limit: The limiting V magnitude.

    Returns:
        10^(0.4 (limit - V)); below 1 when the satellite already meets the limit.
    """
    return 10 ** (0.4 * (np.asarray(limit) - np.asarray(satellite_mag)))
