"""Centralized configuration, constants, and density-regime definitions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Repository paths
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs"
DEFAULT_FIGURES_DIR = DEFAULT_OUTPUT_DIR / "figures"
DEFAULT_TABLES_DIR = DEFAULT_OUTPUT_DIR / "tables"

# Temporal windows
POP_START_YEAR = 1990
DINS_START_YEAR = 2013

# CAL FIRE FRAP ignition cause code lookup
CAUSE_DICT: dict[int, str] = {
    1: "Lightning",
    2: "Equipment Use",
    3: "Smoking",
    4: "Campfire",
    5: "Debris",
    6: "Railroad",
    7: "Arson",
    8: "Playing with Fire",
    9: "Miscellaneous",
    10: "Vehicle",
    11: "Power Line",
    12: "Firefighter Training",
    13: "Non-Firefighter Training",
    14: "Unknown/Unidentified",
    15: "Structure",
    16: "Aircraft",
    17: "Volcanic",
    18: "Escaped Prescribed Burn",
    19: "Illegal Alien Campfire",
}

ANTHROPOGENIC_CAUSE_CODES: frozenset[int] = frozenset(
    {2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 18, 19}
)
ANTHROPOGENIC_LABEL = "Anthropogenic Ignition Sources"
NATURAL_UNKNOWN_LABEL = "Natural or Unknown Ignition Sources"


@dataclass(frozen=True)
class DensityRegimeSpec:
    """Canonical definition of a log10 population density regime (persons / km²)."""

    name: str
    log10_lo: float
    log10_hi: float
    color: str
    tint: str
    text_dark: str
    range_label: str
    short_range: str
    log_range: str


# Six uniform 1-decade population density regimes (boundaries: 0.1, 1, 10, 100, 1,000 /km²)
DENSITY_REGIMES: tuple[DensityRegimeSpec, ...] = (
    DensityRegimeSpec(
        name="Wildland",
        log10_lo=-5.0,
        log10_hi=-1.0,
        color="#2563eb",
        tint="#eff6ff",
        text_dark="#1e40af",
        range_label="< 0.1 persons / km²",
        short_range="< 0.1 /km²",
        log_range="log₁₀ ρ < −1",
    ),
    DensityRegimeSpec(
        name="Rural",
        log10_lo=-1.0,
        log10_hi=0.0,
        color="#0891b2",
        tint="#ecfeff",
        text_dark="#155e75",
        range_label="0.1 – 1 persons / km²",
        short_range="0.1–1 /km²",
        log_range="−1 ≤ log₁₀ ρ < 0",
    ),
    DensityRegimeSpec(
        name="Exurban",
        log10_lo=0.0,
        log10_hi=1.0,
        color="#16a34a",
        tint="#f0fdf4",
        text_dark="#166534",
        range_label="1 – 10 persons / km²",
        short_range="1–10 /km²",
        log_range="0 ≤ log₁₀ ρ < 1",
    ),
    DensityRegimeSpec(
        name="Suburban",
        log10_lo=1.0,
        log10_hi=2.0,
        color="#f59e0b",
        tint="#fffbeb",
        text_dark="#b45309",
        range_label="10 – 100 persons / km²",
        short_range="10–100 /km²",
        log_range="1 ≤ log₁₀ ρ < 2",
    ),
    DensityRegimeSpec(
        name="Urban",
        log10_lo=2.0,
        log10_hi=3.0,
        color="#ea580c",
        tint="#fff7ed",
        text_dark="#9a3412",
        range_label="100 – 1,000 persons / km²",
        short_range="100–1,000 /km²",
        log_range="2 ≤ log₁₀ ρ < 3",
    ),
    DensityRegimeSpec(
        name="Dense Urban",
        log10_lo=3.0,
        log10_hi=5.0,
        color="#dc2626",
        tint="#fef2f2",
        text_dark="#991b1b",
        range_label="1,000+ persons / km²",
        short_range="1,000+ /km²",
        log_range="log₁₀ ρ ≥ 3",
    ),
)

DENSITY_BANDS: list[tuple[float, float, str, str]] = [
    (r.log10_lo, r.log10_hi - r.log10_lo, r.color, r.name) for r in DENSITY_REGIMES
]


def assign_density_regime(log10_density: float) -> str:
    """Assign a log10(persons/km²) value to one of the six canonical density regimes."""
    for spec in DENSITY_REGIMES[:-1]:
        if log10_density < spec.log10_hi:
            return spec.name
    return DENSITY_REGIMES[-1].name


def classify_cause_group(cause_code: int | float | None) -> str:
    """Classify a numeric FRAP cause code into Anthropogenic vs Natural/Unknown."""
    if cause_code is None:
        return NATURAL_UNKNOWN_LABEL
    try:
        code = int(cause_code)
    except (ValueError, TypeError):
        return NATURAL_UNKNOWN_LABEL
    if code in ANTHROPOGENIC_CAUSE_CODES:
        return ANTHROPOGENIC_LABEL
    return NATURAL_UNKNOWN_LABEL
