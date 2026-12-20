"""Load the saved results that ``megawatts.run`` writes.

``run.py`` computes and writes; this module only reads, so the checks and figures do
not import the analysis code to get at its output.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from megawatts.constants import MASS_FILE, RESULTS_FILE
from megawatts.errors import MissingResultsError


def load_results() -> dict[str, Any]:
    """Every number on the poster, from ``results/results.json``.

    Raises ``MissingResultsError`` with the command to run when the file is missing.
    """
    if not RESULTS_FILE.exists():
        raise MissingResultsError(
            f"{RESULTS_FILE} is missing: run 'python -m megawatts.run' first"
        )
    with RESULTS_FILE.open() as file:
        return json.load(file)


def load_mass_samples() -> np.ndarray:
    """Mass per kW of the 200,000 Monte Carlo designs, from ``data/mc_mass.npy``.

    Raises ``MissingResultsError`` with the command to run when the file is missing.
    """
    if not MASS_FILE.exists():
        raise MissingResultsError(
            f"{MASS_FILE} is missing: run 'python -m megawatts.run' first"
        )
    return np.load(MASS_FILE)
