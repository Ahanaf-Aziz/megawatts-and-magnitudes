"""Exceptions raised by the package."""

from __future__ import annotations


class MegawattsError(Exception):
    """Base exception for the Megawatts and Magnitudes package."""


class MissingResultsError(MegawattsError):
    """Raised when the saved results are needed but have not been made yet."""


class UnphysicalResultError(MegawattsError):
    """Raised when a radiator would absorb more heat than it can emit."""
