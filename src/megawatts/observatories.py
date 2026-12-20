"""Dark hours when a satellite straight overhead is still sunlit, at three sites.

Formula (shadow of a spherical Earth)::

    d_shadow = arccos(R_E / (R_E + h))

A satellite at height ``h`` overhead is sunlit while the Sun is less than
``d_shadow`` below the horizon. ``R_E`` is Earth's radius, 6,371 km.

Shadow model
------------
Earth's shadow is taken as a cylinder with no atmosphere: refraction and the
penumbra are left out. The numbers are time windows for one satellite overhead,
not counts of satellites.

Dark sky
--------
The sky counts as dark once the Sun is 18 degrees below the horizon, the end of
astronomical twilight. The Sun's position comes from Skyfield and the JPL DE421
ephemeris shipped with skyfield-data, so nothing is downloaded.
"""

from __future__ import annotations

import warnings

import numpy as np
from skyfield.api import Loader, wgs84
from skyfield_data import get_skyfield_data_path

from megawatts.constants import (
    DARK_SKY_DEPRESSION_DEG,
    EARTH_RADIUS_KM,
    SITES,
    STEP_MIN,
    YEAR,
)


def shadow_depression_deg(altitude_km: np.ndarray | float) -> np.ndarray:
    """How far down the Sun must be before a satellite overhead enters the shadow.

    Args:
        altitude_km: Satellite altitude, in km.

    Returns:
        Angle of the Sun below the horizon, in degrees.

    Raises:
        ValueError: If an altitude is not positive.
    """
    altitude = np.asarray(altitude_km, dtype=float)
    if np.any(altitude <= 0):
        raise ValueError("altitude must be positive")
    return np.degrees(np.arccos(EARTH_RADIUS_KM / (EARTH_RADIUS_KM + altitude)))


def sun_altitudes(
    site: str, *, year: int = YEAR, step_min: int = STEP_MIN
) -> tuple[np.ndarray, np.ndarray]:
    """Sun altitude every few minutes for a whole year at one site.

    Computed one month at a time to keep memory low on an 8 GB laptop.

    Args:
        site: A key of ``SITES``.
        year: Calendar year; the first 365 days are used.
        step_min: Minutes between samples.

    Returns:
        The day of year of each sample (0 = 1 January) and the Sun's altitude in
        degrees, both shaped (n_samples,).

    Raises:
        ValueError: If the site is unknown.
    """
    if site not in SITES:
        raise ValueError(f"unknown site {site!r}; choose from {list(SITES)}")
    with warnings.catch_warnings():
        # skyfield-data ships an expired Earth-orientation file. It is not used:
        # the timescale below is Skyfield's built-in one.
        warnings.filterwarnings(
            "ignore",
            message="The file finals2000A.all has expired",
            category=RuntimeWarning,
        )
        data_path = get_skyfield_data_path()
    loader = Loader(data_path, expire=False, verbose=False)
    timescale = loader.timescale(builtin=True)
    ephemeris = loader("de421.bsp")
    latitude, longitude, elevation = SITES[site]
    observer = ephemeris["earth"] + wgs84.latlon(
        latitude, longitude, elevation_m=elevation
    )
    samples_per_day = 24 * 60 // step_min

    day_chunks = []
    altitude_chunks = []
    for first_day in range(0, 365, 31):
        n_days = min(31, 365 - first_day)
        minutes = np.arange(0, n_days * 24 * 60, step_min)
        times = timescale.utc(year, 1, 1 + first_day, 0, minutes)
        altitude, _, _ = observer.at(times).observe(ephemeris["sun"]).apparent().altaz()
        altitude_chunks.append(altitude.degrees)
        day_chunks.append(first_day + np.arange(minutes.size) // samples_per_day)
    ephemeris.close()
    return np.concatenate(day_chunks), np.concatenate(altitude_chunks)


def sunlit_dark_hours(
    sun_altitude_deg: np.ndarray, altitude_km: float, *, step_min: int = STEP_MIN
) -> tuple[np.ndarray, float]:
    """Samples with a dark sky and a sunlit satellite overhead, and their hours.

    Args:
        sun_altitude_deg: Sun altitude of each sample, in degrees.
        altitude_km: Satellite altitude, in km.
        step_min: Minutes between samples.

    Returns:
        A boolean array marking those samples, and their total in hours.
    """
    depression_deg = -sun_altitude_deg
    is_sunlit_dark = (depression_deg >= DARK_SKY_DEPRESSION_DEG) & (
        depression_deg < shadow_depression_deg(altitude_km)
    )
    return is_sunlit_dark, is_sunlit_dark.sum() * step_min / 60
