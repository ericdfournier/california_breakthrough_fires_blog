"""End-to-end verification tests for california_breakthrough_fires_blog."""

from __future__ import annotations

import json
from pathlib import Path

from california_breakthrough_fires_blog.cli import main
from california_breakthrough_fires_blog.config import DATA_DIR
from california_breakthrough_fires_blog.io import (
    load_all_fires_annual,
    load_cause_backfills,
    load_fire2pop,
    load_fire_perimeters,
    verify_data_integrity,
)


def test_bundled_data_integrity_and_shapes() -> None:
    res = verify_data_integrity(DATA_DIR)
    assert res["ok"] is True

    perims = load_fire_perimeters(DATA_DIR)
    f2p = load_fire2pop(DATA_DIR)
    annual = load_all_fires_annual(DATA_DIR)
    backfills = load_cause_backfills(DATA_DIR)

    assert len(perims) == 23334
    assert len(f2p) == 9636
    assert int(annual["year_"].min()) == 1878
    assert int(annual["year_"].max()) == 2025
    assert len(backfills) == 35


def test_cli_verify_and_tables(tmp_path: Path) -> None:
    rc = main(["verify", "--output-dir", str(tmp_path)])
    assert rc == 0

    metrics_path = tmp_path / "tables" / "report_headline_metrics.json"
    regime_path = tmp_path / "tables" / "density_regime_summary.csv"
    assert metrics_path.exists()
    assert regime_path.exists()

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["scope"]["frap_total_perimeters"] == 23334
    assert metrics["scope"]["dins_destroyed_capture_pct"] == 99.6
    assert metrics["decoupling"]["structures_2025"] == 18501
    assert metrics["anomalies"]["n_unweighted_gt3sigma_2017_2025"] == 16


def test_cli_full_reproduce(tmp_path: Path) -> None:
    rc = main(["reproduce", "--output-dir", str(tmp_path)])
    assert rc == 0

    figures_dir = tmp_path / "figures"
    tables_dir = tmp_path / "tables"

    expected_figures = [
        "fig01_wildfire_burn_area_bubble_timeline_by_cause.png",
        "fig02_area_weighted_interpolation_methodology.png",
        "fig02_area_weighted_interpolation_methodology.svg",
        "fig03_wildfire_burned_area_and_structures_drilldown_by_cause.png",
        "fig04_wildfire_size_density_correlation_by_cause.png",
        "fig05_population_density_regime_rationale.png",
        "fig05_population_density_regime_rationale.svg",
        "fig06_wildfire_event_exposure_pareto_front.png",
        "fig07_wildfire_frequency_envelope_expansion.png",
        "fig08_wildfire_impacted_population_envelope_expansion.png",
        "fig09_wildfire_mahalanobis_weighted_alpha067_diagnostics.png",
    ]
    for fname in expected_figures:
        fpath = figures_dir / fname
        assert fpath.exists(), f"Missing expected figure: {fname}"
        assert fpath.stat().st_size > 10_000, f"Unexpectedly small figure: {fname}"

    expected_tables = [
        "cause_size_density_correlations.csv",
        "cause_impacted_population_tests.csv",
        "density_regime_summary.csv",
        "fire_anomalies.csv",
        "report_headline_metrics.json",
    ]
    for fname in expected_tables:
        fpath = tables_dir / fname
        assert fpath.exists(), f"Missing expected table: {fname}"
        assert fpath.stat().st_size > 500, f"Unexpectedly small table: {fname}"
