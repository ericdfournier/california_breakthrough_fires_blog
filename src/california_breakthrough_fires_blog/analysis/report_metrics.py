"""Compute Section 5 density-regime summary table and verify report headline metrics."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from california_breakthrough_fires_blog.analysis.anomalies import compute_fire_anomalies
from california_breakthrough_fires_blog.analysis.cause_correlations import (
    compute_size_density_correlations,
    load_fire2pop_data,
)
from california_breakthrough_fires_blog.config import (
    ANTHROPOGENIC_LABEL,
    DATA_DIR,
    DEFAULT_TABLES_DIR,
    DENSITY_REGIMES,
    assign_density_regime,
)
from california_breakthrough_fires_blog.io import (
    load_cause_backfills,
    load_data_manifest,
    load_fire2pop,
    load_fire_perimeters,
)

logger = logging.getLogger(__name__)


def build_density_regime_table(fire2pop: pd.DataFrame) -> pd.DataFrame:
    """Compute the Section 5 six-regime population density summary table."""
    df = fire2pop[(fire2pop["burn_area_km2"] > 0) & (fire2pop["area_weighted_pop_density_km2"] > 0)].copy()
    df["log10_density"] = np.log10(df["area_weighted_pop_density_km2"].astype(float))
    df["density_regime"] = df["log10_density"].map(assign_density_regime)
    df["structures_damaged_destroyed"] = (
        df["structures_destroyed"].fillna(0) + df["structures_damaged"].fillna(0)
    )

    total_fires = len(df)
    total_area = float(df["burn_area_km2"].sum())
    total_pop = float(df["impacted_population"].sum())
    total_struct = float(df["structures_damaged_destroyed"].sum())

    rows: list[dict[str, Any]] = []
    for spec in DENSITY_REGIMES:
        sub = df[df["density_regime"] == spec.name]
        n_fires = len(sub)
        area = float(sub["burn_area_km2"].sum())
        pop = float(sub["impacted_population"].sum())
        struct = float(sub["structures_damaged_destroyed"].sum())
        rows.append(
            {
                "density_regime": spec.name,
                "density_range": spec.short_range,
                "n_fires_1990_2025": n_fires,
                "fires_pct": round(100.0 * n_fires / total_fires, 2),
                "burn_area_km2": round(area, 2),
                "burn_area_pct": round(100.0 * area / total_area, 2),
                "impacted_population": round(pop, 1),
                "impacted_population_pct": round(100.0 * pop / total_pop, 2),
                "structures_damaged_destroyed_2013_2025": int(round(struct)),
                "structures_pct": round(100.0 * struct / total_struct, 2) if total_struct > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def compute_report_headline_metrics(
    data_dir: Path = DATA_DIR,
    tables_dir: Path = DEFAULT_TABLES_DIR,
) -> dict[str, Any]:
    """Compute and export the Section 5 table and key headline statistics cited in the report."""
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)

    perims = load_fire_perimeters(data_dir)
    f2p = load_fire2pop(data_dir)
    backfills = load_cause_backfills(data_dir)
    manifest = load_data_manifest(data_dir)
    dins_raw = manifest["dins_archive_totals"]

    # Section 1: Data Scope
    dated = perims.dropna(subset=["year_"]).copy()
    dated["year_"] = dated["year_"].astype(int)
    dins_matched = f2p[f2p["has_dins_data"].fillna(False)]
    dins_with_loss = dins_matched[
        (dins_matched["structures_destroyed"].fillna(0) + dins_matched["structures_damaged"].fillna(0)) > 0
    ]
    matched_destroyed = int(dins_matched["structures_destroyed"].fillna(0).sum())
    matched_damaged = int(dins_matched["structures_damaged"].fillna(0).sum())
    matched_inspected = int(dins_matched["dins_inspected_total"].fillna(0).sum())

    # Section 1: Cause backfill audit
    eligible_bf = backfills[backfills["likelihood_grade"].isin(["Confirmed (Official)", "High"])]

    # Section 2: Historical timeline (1878-2025)
    total_area_all = float(dated["burn_area_km2"].sum())
    area_2000_2025 = float(dated.loc[dated["year_"] >= 2000, "burn_area_km2"].sum())
    n_2000_2025 = int((dated["year_"] >= 2000).sum())
    area_1990_2025 = float(f2p["burn_area_km2"].sum())
    area_2017_2025 = float(f2p.loc[f2p["year_"] >= 2017, "burn_area_km2"].sum())

    # Section 3: Decoupling area vs consequence
    f2p_struct = f2p["structures_destroyed"].fillna(0) + f2p["structures_damaged"].fillna(0)
    total_pop_1990_2025 = float(f2p["impacted_population"].sum())
    pop_2017_2025 = float(f2p.loc[f2p["year_"] >= 2017, "impacted_population"].sum())
    total_struct_all = int(f2p_struct.sum())
    struct_2017_2025 = int(f2p_struct[f2p["year_"] >= 2017].sum())

    s2020_area = float(f2p.loc[f2p["year_"] == 2020, "burn_area_km2"].sum())
    s2020_struct = int(f2p_struct[f2p["year_"] == 2020].sum())
    s2025_area = float(f2p.loc[f2p["year_"] == 2025, "burn_area_km2"].sum())
    s2025_struct = int(f2p_struct[f2p["year_"] == 2025].sum())

    anthro_2018_struct = int(f2p_struct[(f2p["year_"] == 2018) & (f2p["cause_group"] == ANTHROPOGENIC_LABEL)].sum())
    total_2018_struct = int(f2p_struct[f2p["year_"] == 2018].sum())
    anthro_2025_struct = int(f2p_struct[(f2p["year_"] == 2025) & (f2p["cause_group"] == ANTHROPOGENIC_LABEL)].sum())

    # Section 4: Size-density correlations
    corr_df = load_fire2pop_data(data_dir)
    corr_bundle = compute_size_density_correlations(corr_df)

    # Section 5: Six density regimes table
    regime_df = build_density_regime_table(f2p)
    regime_csv = tables_dir / "density_regime_summary.csv"
    regime_df.to_csv(regime_csv, index=False)

    # Section 6C: Anomalies (alpha = 0.67 + unweighted + KDE)
    anom_df, _ = compute_fire_anomalies(
        data_dir=data_dir,
        tables_dir=tables_dir,
        density_weight=0.67,
    )
    comp = anom_df[anom_df["is_upper_right_compound"]]
    n_gt3_2017_2025 = int(((comp["year_"] >= 2017) & (comp["mahalanobis_d"] > 3.0)).sum())
    n_gt3_1990_1999 = int(((comp["year_"] <= 1999) & (comp["mahalanobis_d"] > 3.0)).sum())
    n_gt3_2010_2016 = int(((comp["year_"] >= 2010) & (comp["year_"] <= 2016) & (comp["mahalanobis_d"] > 3.0)).sum())

    def _fire_scores(name: str, yr: int) -> dict[str, float]:
        sub = anom_df[
            (anom_df["fire_name"].fillna("").str.upper().str.strip() == name.upper())
            & (anom_df["year_"] == yr)
        ]
        if sub.empty:
            return {}
        r = sub.iloc[0]
        return {
            "weighted_mahalanobis_d_alpha067": round(float(r["weighted_mahalanobis_d"]), 2),
            "mahalanobis_d": round(float(r["mahalanobis_d"]), 2),
            "historical_kde_surprisal": round(float(r["historical_kde_surprisal"]), 2),
        }

    # Section 7: Power line exposure
    pl = f2p[f2p["cause_desc"] == "Power Line"]

    metrics: dict[str, Any] = {
        "scope": {
            "frap_total_perimeters": int(len(perims)),
            "frap_dated_perimeters": int(len(dated)),
            "fire2pop_1990_2025_perimeters": int(len(f2p)),
            "positive_density_perimeters": int(len(corr_df)),
            "dins_raw_inspected": int(dins_raw["total_inspected_structures"]),
            "dins_matched_perimeters": int(len(dins_matched)),
            "dins_matched_perimeters_with_loss": int(len(dins_with_loss)),
            "dins_matched_points": matched_inspected,
            "dins_destroyed_capture_pct": round(100.0 * matched_destroyed / dins_raw["total_destroyed"], 1),
            "dins_damaged_capture_pct": round(100.0 * matched_damaged / dins_raw["total_damaged"], 1),
            "cause_backfill_audited_count": int(len(backfills)),
            "cause_backfill_confirmed_high_count": int(len(eligible_bf)),
            "cause_backfill_impacted_pop": int(round(eligible_bf["impacted_population"].sum())),
        },
        "timeline": {
            "total_burned_area_km2_1878_2025": round(total_area_all, 1),
            "burned_area_km2_2000_2025": round(area_2000_2025, 1),
            "burned_area_pct_2000_2025": round(100.0 * area_2000_2025 / total_area_all, 1),
            "dated_fires_2000_2025": n_2000_2025,
            "dated_fires_pct_2000_2025": round(100.0 * n_2000_2025 / len(dated), 1),
            "burned_area_pct_2017_2025_of_1990_2025": round(100.0 * area_2017_2025 / area_1990_2025, 1),
        },
        "decoupling": {
            "area_2020_km2": round(s2020_area, 1),
            "structures_2020": s2020_struct,
            "area_2025_km2": round(s2025_area, 1),
            "structures_2025": s2025_struct,
            "pop_2017_2025_pct": round(100.0 * pop_2017_2025 / total_pop_1990_2025, 1),
            "structures_2017_2025_pct": round(100.0 * struct_2017_2025 / total_struct_all, 1),
            "anthro_structures_2018_pct": round(100.0 * anthro_2018_struct / total_2018_struct, 1),
            "anthro_structures_2025_pct": round(100.0 * anthro_2025_struct / s2025_struct, 1),
        },
        "correlations": {
            "pooled_pearson_r": round(
                float(
                    corr_bundle["summary_df"]
                    .loc[corr_bundle["summary_df"]["level"] == "pooled", "pearson_r_log10"]
                    .iloc[0]
                ),
                3,
            ),
            "omnibus_cochran_Q": round(float(corr_bundle["omnibus"]["Q"]), 2),
            "omnibus_df": int(corr_bundle["omnibus"]["df"]),
            "omnibus_p": float(corr_bundle["omnibus"]["p"]),
        },
        "density_regimes": {
            "table_csv": str(regime_csv),
            "urban_burned_area_pct": float(regime_df.loc[regime_df["density_regime"] == "Urban", "burn_area_pct"].iloc[0]),
            "urban_impacted_pop_pct": float(regime_df.loc[regime_df["density_regime"] == "Urban", "impacted_population_pct"].iloc[0]),
            "urban_structures_pct": float(regime_df.loc[regime_df["density_regime"] == "Urban", "structures_pct"].iloc[0]),
        },
        "anomalies": {
            "n_compound_upper_right": int(len(comp)),
            "n_unweighted_gt3sigma_2017_2025": n_gt3_2017_2025,
            "n_unweighted_gt3sigma_1990_1999": n_gt3_1990_1999,
            "n_unweighted_gt3sigma_2010_2016": n_gt3_2010_2016,
            "landmarks": {
                "Woolsey_2018": _fire_scores("WOOLSEY", 2018),
                "Eaton_2025": _fire_scores("EATON", 2025),
                "Camp_2018": _fire_scores("CAMP", 2018),
                "Thomas_2017": _fire_scores("THOMAS", 2017),
                "Palisades_2025": _fire_scores("PALISADES", 2025),
            },
        },
        "policy": {
            "power_line_mean_impacted_pop": round(float(pl["impacted_population"].mean()), 1),
            "power_line_cumulative_impacted_pop": int(round(pl["impacted_population"].sum())),
        },
    }

    metrics_path = tables_dir / "report_headline_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote density regime table to %s and headline metrics to %s", regime_csv, metrics_path)
    return metrics
