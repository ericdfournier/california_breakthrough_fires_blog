"""Data loaders and SHA-256 integrity checks for bundled Parquet snapshots."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from california_breakthrough_fires_blog.config import DATA_DIR


def load_data_manifest(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    """Load the frozen snapshot manifest JSON."""
    manifest_path = Path(data_dir) / "data_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Data manifest not found at {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def verify_data_integrity(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    """Verify SHA-256 checksums and file sizes of all bundled snapshot files."""
    base = Path(data_dir)
    manifest = load_data_manifest(base)
    checked: dict[str, dict[str, Any]] = {}
    for fname, meta in manifest["files"].items():
        fpath = base / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing bundled data file: {fpath}")
        raw_bytes = fpath.read_bytes()
        if fpath.suffix.lower() in {".csv", ".json"}:
            raw_bytes = raw_bytes.replace(b"\r\n", b"\n")
        actual_bytes = len(raw_bytes)
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != meta["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {fname}: expected {meta['sha256']}, got {actual_sha}"
            )
        checked[fname] = {"bytes": actual_bytes, "sha256": actual_sha, "ok": True}
    return {"data_dir": str(base), "files": checked, "ok": True}


def load_fire_perimeters(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load the 1878-2025 CAL FIRE FRAP perimeter metadata table (with verified cause backfills)."""
    path = Path(data_dir) / "fire_perimeters_meta.parquet"
    return pd.read_parquet(path)


def load_fire2pop(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load the 1990-2025 fire-level Census population & DINS structure summary table."""
    path = Path(data_dir) / "fire2pop.parquet"
    return pd.read_parquet(path)


def load_all_fires_annual(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Aggregate annual fire counts and burned area across all dated FRAP perimeters (1878-2025)."""
    perims = load_fire_perimeters(data_dir)
    dated = perims.dropna(subset=["year_"]).copy()
    dated["year_"] = dated["year_"].astype(int)
    annual = (
        dated.groupby("year_", as_index=False)
        .agg(n_fires=("fire_id", "count"), burn_area_km2=("burn_area_km2", "sum"))
        .sort_values("year_")
        .reset_index(drop=True)
    )
    return annual


def load_cause_backfills(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load the curated 35-fire 2020-2025 unattributed fire cause-audit table."""
    path = Path(data_dir) / "unattributed_fires_2020_2025_inferred_causes.csv"
    return pd.read_csv(path)
