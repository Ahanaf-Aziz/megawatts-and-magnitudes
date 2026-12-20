"""Fixed inputs shared across the package, each with its source.

Numbers taken from a paper or a company page keep that source's value. Numbers we
chose ourselves are marked "ours" and explained in ``notes.md``.

Units
-----
Every name carries its unit (``_km``, ``_kw``, ``_m2``, ``_deg``). The model works in
the units its sources quote: kW of computing, kg per kW, km of altitude and $ per kg.
Watts and metres appear only where an equation needs them, and are converted there.

Paths
-----
Paths are relative, so run every command from the repository root.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path

# Physics.
STEFAN_BOLTZMANN_W_M2_K4 = 5.670374419e-8
EARTH_RADIUS_KM = 6371.0
# Apparent V magnitude of the Sun, as in Boley, Lawler and Rein (2026), Eq. 2.
SUN_MAGNITUDE = -26.77

# One orbit at about 600 km takes 96 minutes. Used for the eclipse length (ours).
ORBIT_PERIOD_H = 1.6

# JPL's base case for 1 MW of computing: Turyshev (2026), Sec. IX G, Table X.
JPL_TABLE_X = {
    "solar": 16.9,
    "radiator": 12.5,
    "subtotal": 29.4,
    "solar_area": 5640,
    "radiator_area": 2500,
}

# Battery settings held at the base case in the Monte Carlo (Turyshev 2026, Table X).
BATTERY_EFF = 0.90
BATTERY_EOL = 0.80

# Ground data centre cost per kW: Turyshev (2026), abstract and Sec. XII.
# Falcon 9 lists $74M for up to 22,000 kg to low Earth orbit (SpaceX Capabilities
# and Services, 2026; also Turyshev's ref. 38). Hoped-for Starship price: van
# Berkel (2026).
GROUND_COST_PER_KW = (10_000, 20_000, 40_000)
FALCON9_PRICE_USD = 74e6
FALCON9_LEO_KG = 22_000
STARSHIP_HOPE_PER_KG = 200

# SpaceX AI1, the Starmind satellite (SpaceX Starmind page, August 2026 design).
# The page does not say which power the 75 kW per ton counts, so both readings are
# kept. A ton is taken as 1,000 kg (ours).
AI1_PEAK_KW = 250
AI1_AVERAGE_KW = 175
AI1_KW_PER_TON = 75
AI1_SOLAR_KW = 210
AI1_SOLAR_W_PER_M2 = 250
AI1_RADIATOR_M2 = 160

# The FCC lets Starmind fly up to 600 km until SpaceX files a final debris plan
# (FCC order DA 26-1273, 25 November 2026); its highest shell reaches 1,002 km.
REFERENCE_ALTITUDE_KM = 600
HIGH_ALTITUDE_KM = 1000

# Lambertian sphere: Boley, Lawler and Rein (2026), Sec. 2.4, Eq. 2.
ALBEDO = 0.2
EXTINCTION_MAG_PER_AIRMASS = 0.15
# Ours: Sun on the observer's horizon. See "Viewing geometry" in brightness.py.
PHASE_DEG = 90.0

# IAU CPS (2024), as quoted by Boley et al. (2026), Sec. 1: fainter than V = 7 up
# to 550 km, and 7 + 2.5 log10(h / 550 km) higher up.
IAU_MAG = 7.0
IAU_ALTITUDE_KM = 550.0

# Mean magnitudes adjusted to 1,000 km: Mallama and Cole (2026).
# Panel areas in m²: AST SpaceMobile.
BLUEBIRD = {"Block 1": (64, 3.77), "Block 2 (BlueBird 6)": (223, 4.32)}
BLUEBIRD_BLOCK1_APPARENT_MAG = 3.30

# Latitude N (deg), longitude E (deg), elevation (m): IIA and ARIES site pages.
SITES = {
    "Hanle (IAO)": (32 + 46 / 60 + 46 / 3600, 78 + 57 / 60 + 51 / 3600, 4500),
    "Devasthal": (29.36, 79.68, 2424),
    "Kavalur (VBO)": (12 + 34 / 60, 78 + 50 / 60, 750),
}
# The sky is dark once the Sun is 18 degrees down (end of astronomical twilight).
DARK_SKY_DEPRESSION_DEG = 18.0
YEAR = 2027
STEP_MIN = 4

# Monte Carlo and Sobol. A fixed seed, so every number can be reproduced exactly.
N_DESIGNS = 200_000
SOBOL_BASE = 2**14
RNG_SEED = 2026

RESULTS_DIR = Path("results")
DATA_DIR = Path("data")  # Monte Carlo samples: remade by megawatts.run, Git-ignored
FIGURES_DIR = Path("figures")
RESULTS_FILE = RESULTS_DIR / "results.json"
RUN_CONFIG_FILE = RESULTS_DIR / "run_config.json"
MASS_FILE = DATA_DIR / "mc_mass.npy"
REFLECTIVE_FILE = DATA_DIR / "mc_reflective.npy"


class SobolOutput(str, Enum):
    """Model outputs whose Sobol indices are computed."""

    MASS = "mass"
    REFLECTIVE_AREA = "reflective_m2_per_mw"
