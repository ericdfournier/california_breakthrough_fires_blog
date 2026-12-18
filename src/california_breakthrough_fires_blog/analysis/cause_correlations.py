"""Standalone publication forest plot of fire size vs. population density correlation by ignition source.

Evaluates Pearson r on log10(area_weighted_pop_density_km2) vs. log10(burn_area_km2)
(with 95% Fisher-z confidence intervals) and nonparametric Spearman rank correlation (rho)
across CAL FIRE FRAP ignition sources using the full 1990–2025 PostGIS dataset (grid_fire.fire2pop).
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from california_breakthrough_fires_blog.config import (
    ANTHROPOGENIC_LABEL,
    DATA_DIR,
    DEFAULT_FIGURES_DIR,
    DEFAULT_TABLES_DIR,
    NATURAL_UNKNOWN_LABEL,
)
from california_breakthrough_fires_blog.io import load_fire2pop
from california_breakthrough_fires_blog.plotting.cause_bubble_timeline import (
    COLOR_ANTHROPOGENIC,
    COLOR_LIGHTNING,
    COLOR_UNKNOWN_MISC,
)
from california_breakthrough_fires_blog.plotting.figures import (
    ACCENT_PRIMARY,
    BORDER_COLOR,
    GRID_COLOR,
    LIGHT_BG,
    MUTED_TEXT,
    TEXT_COLOR,
    _style_light_axes,
    apply_light_theme,
)

matplotlib.use("Agg")

logger = logging.getLogger(__name__)

FOREST_MIN_N = 25
OMNIBUS_MIN_N = 30

OUTPUT_CSV = DEFAULT_TABLES_DIR / "cause_size_density_correlations.csv"
OUTPUT_FIG = DEFAULT_FIGURES_DIR / "fig04_wildfire_size_density_correlation_by_cause.png"


def _normal_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _chi2_sf(x: float, df: int) -> float:
    if x <= 0.0:
        return 1.0
    if df % 2 == 0:
        k = df // 2
        hx = 0.5 * x
        term = total = 1.0
        for j in range(1, k):
            term *= hx / j
            total += term
        return min(1.0, max(0.0, math.exp(-hx) * total))
    k = (df - 1) // 2
    hx = 0.5 * x
    sf = math.erfc(math.sqrt(hx))
    if k > 0:
        term = acc = math.sqrt(x)
        for j in range(2, k + 1):
            term *= x / (2 * j - 1)
            acc += term
        sf += math.sqrt(2.0 / math.pi) * math.exp(-hx) * acc
    return min(1.0, max(0.0, sf))


def _fisher_r_ci(r: float, n: int, z_crit: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 3 or not np.isfinite(r) or abs(r) >= 1.0:
        return (np.nan, np.nan)
    z = math.atanh(r)
    se = 1.0 / math.sqrt(n - 3)
    return (math.tanh(z - z_crit * se), math.tanh(z + z_crit * se))


def _pearson_p_value(r: float, n: int) -> float:
    if n <= 3 or not np.isfinite(r) or abs(r) >= 1.0:
        return np.nan
    z = abs(math.atanh(r)) * math.sqrt(n - 3)
    return 2.0 * _normal_sf(z)


def _fisher_z_diff_test(r1: float, n1: int, r2: float, n2: int) -> tuple[float, float]:
    if n1 <= 3 or n2 <= 3 or abs(r1) >= 1.0 or abs(r2) >= 1.0:
        return (np.nan, np.nan)
    se = math.sqrt(1.0 / (n1 - 3) + 1.0 / (n2 - 3))
    z_stat = (math.atanh(r1) - math.atanh(r2)) / se
    return (z_stat, 2.0 * _normal_sf(abs(z_stat)))


def _spearman_r(x: pd.Series, y: pd.Series) -> float:
    return float(x.rank(method="average").corr(y.rank(method="average")))


def _sig_stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _semantic_color(cause_code: int | None, cause_group: str) -> str:
    if cause_code == 1:
        return COLOR_LIGHTNING
    if cause_group == ANTHROPOGENIC_LABEL:
        return COLOR_ANTHROPOGENIC
    if cause_group == "All":
        return ACCENT_PRIMARY
    return COLOR_UNKNOWN_MISC


def load_fire2pop_data(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    df = load_fire2pop(data_dir)
    df = df[(df["burn_area_km2"] > 0) & (df["area_weighted_pop_density_km2"] > 0)].copy()
    logger.info("Loaded %d positive-density fire events from %s", len(df), data_dir)
    return _prep(df)


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["cause"] = out["cause"].fillna(14).astype(int)
    out["log_area"] = np.log10(out["burn_area_km2"].astype(float))
    out["log_dens"] = np.log10(out["area_weighted_pop_density_km2"].astype(float))
    return out


def compute_size_density_correlations(df: pd.DataFrame) -> dict:
    records: list[dict] = []

    def _summarize(sub: pd.DataFrame, level: str, code: int | None, label: str, grp: str) -> dict:
        n = len(sub)
        if n >= 5:
            x = sub["log_dens"].to_numpy(dtype=float)
            y = sub["log_area"].to_numpy(dtype=float)
            r = float(np.corrcoef(x, y)[0, 1])
            lo, hi = _fisher_r_ci(r, n)
            p = _pearson_p_value(r, n)
            rho = _spearman_r(sub["area_weighted_pop_density_km2"], sub["burn_area_km2"])
            slope = float(np.polyfit(x, y, 1)[0])
        else:
            r = lo = hi = p = rho = slope = np.nan
        return {
            "level": level,
            "cause": code,
            "label": label,
            "cause_group": grp,
            "n_fires": n,
            "pearson_r_log10": r,
            "ci95_low": lo,
            "ci95_high": hi,
            "p_value": p,
            "spearman_rho": rho,
            "ols_slope_log10": slope,
            "median_burn_area_km2": float(sub["burn_area_km2"].median()),
            "median_pop_density_km2": float(sub["area_weighted_pop_density_km2"].median()),
            "total_burn_area_km2": float(sub["burn_area_km2"].sum()),
        }

    records.append(_summarize(df, "pooled", None, "All Fires (Pooled)", "All"))
    for grp, short in (
        (NATURAL_UNKNOWN_LABEL, "Natural / Unknown (Pooled)"),
        (ANTHROPOGENIC_LABEL, "Anthropogenic (Pooled)"),
    ):
        records.append(_summarize(df[df["cause_group"] == grp], "group", None, short, grp))
    for (code, desc, grp), sub in df.groupby(["cause", "cause_desc", "cause_group"]):
        records.append(_summarize(sub, "cause", int(code), str(desc), str(grp)))

    summary_df = pd.DataFrame(records)

    omni_df = summary_df[(summary_df["level"] == "cause") & (summary_df["n_fires"] >= OMNIBUS_MIN_N)]
    zs = np.arctanh(omni_df["pearson_r_log10"].to_numpy(dtype=float))
    ws = omni_df["n_fires"].to_numpy(dtype=float) - 3.0
    z_bar = float(np.sum(ws * zs) / np.sum(ws))
    q_stat = float(np.sum(ws * (zs - z_bar) ** 2))
    q_df = int(len(omni_df) - 1)
    q_p = _chi2_sf(q_stat, q_df)

    g_a = summary_df[summary_df["cause_group"] == ANTHROPOGENIC_LABEL].iloc[0]
    g_n = summary_df[summary_df["cause_group"] == NATURAL_UNKNOWN_LABEL].iloc[0]
    grp_z, grp_p = _fisher_z_diff_test(
        float(g_a["pearson_r_log10"]), int(g_a["n_fires"]),
        float(g_n["pearson_r_log10"]), int(g_n["n_fires"]),
    )

    return {
        "summary_df": summary_df,
        "omnibus": {"Q": q_stat, "df": q_df, "p": q_p, "n_causes": len(omni_df), "min_n": OMNIBUS_MIN_N},
        "group_diff": {"z": grp_z, "p": grp_p},
    }


def plot_size_density_correlation_forest(
    df: pd.DataFrame,
    bundle: dict,
    out_path: Path = OUTPUT_FIG,
) -> Path:
    """Render clean standalone single-panel publication forest plot."""
    apply_light_theme()

    summary_df: pd.DataFrame = bundle["summary_df"]
    omni: dict = bundle["omnibus"]
    gdiff: dict = bundle["group_diff"]

    causes_df = (
        summary_df[(summary_df["level"] == "cause") & (summary_df["n_fires"] >= FOREST_MIN_N)]
        .sort_values("total_burn_area_km2", ascending=False)
        .reset_index(drop=True)
    )
    groups_df = summary_df[summary_df["level"].isin(["pooled", "group"])].copy()
    order_map = {
        "All Fires (Pooled)": 0,
        "Natural / Unknown (Pooled)": 1,
        "Anthropogenic (Pooled)": 2,
    }
    groups_df["_ord"] = groups_df["label"].map(order_map)
    groups_df = groups_df.sort_values("_ord").reset_index(drop=True)
    r_pooled = float(groups_df[groups_df["label"] == "All Fires (Pooled)"]["pearson_r_log10"].iloc[0])

    n_causes = len(causes_df)
    n_groups = len(groups_df)
    y_causes = np.arange(n_causes)[::-1] + (n_groups + 1.1)
    y_groups = np.arange(n_groups)[::-1]
    sep_y = n_groups + 0.05
    y_min, y_max = -0.75, float(y_causes[0]) + 0.95

    fig, ax = plt.subplots(figsize=(11.2, 8.2), dpi=300, facecolor=LIGHT_BG)
    fig.subplots_adjust(left=0.285, right=0.965, top=0.845, bottom=0.145)

    _style_light_axes(ax, grid_axis="x")
    for yv in np.concatenate([y_causes, y_groups]):
        ax.axhline(yv, color=GRID_COLOR, linestyle=":", linewidth=0.55, alpha=0.45, zorder=0)

    ax.axvline(0.0, color=BORDER_COLOR, linestyle="-", linewidth=1.1, alpha=0.85, zorder=1)
    ax.axvline(r_pooled, color=ACCENT_PRIMARY, linestyle="--", linewidth=1.2, alpha=0.70, zorder=1)
    ax.axhline(sep_y, color=GRID_COLOR, linestyle="-", linewidth=1.2, zorder=1)
    ax.axhspan(y_min, sep_y, color="#f8fafc", zorder=0)

    def _draw_row(row: pd.Series, y: float, is_summary: bool) -> None:
        r = float(row["pearson_r_log10"])
        lo = float(row["ci95_low"])
        hi = float(row["ci95_high"])
        rho = float(row["spearman_rho"])
        p = float(row["p_value"])
        code = None if pd.isna(row["cause"]) else int(row["cause"])
        color = _semantic_color(code, str(row["cause_group"]))
        if row["label"] == "Natural / Unknown (Pooled)":
            color = COLOR_UNKNOWN_MISC
        elif row["label"] == "Anthropogenic (Pooled)":
            color = COLOR_ANTHROPOGENIC

        lw = 2.5 if is_summary else 1.9
        ms = 7.6 if is_summary else 6.4
        ax.plot([lo, hi], [y, y], color=color, linewidth=lw, solid_capstyle="round", zorder=3)
        ax.plot(
            r, y, marker="o", markersize=ms, color=color,
            markeredgecolor="#ffffff", markeredgewidth=0.95, zorder=4,
        )
        stars = _sig_stars(p)
        ax.text(
            0.305, y, f"r = {r:+.3f}{stars:<3s}",
            va="center", ha="left",
            fontsize=8.8 if is_summary else 8.5,
            fontweight="bold" if (is_summary or stars) else "normal",
            color=TEXT_COLOR if (is_summary or stars) else MUTED_TEXT,
            family="monospace",
        )

    for idx, row in causes_df.iterrows():
        _draw_row(row, float(y_causes[idx]), is_summary=False)
    for idx, row in groups_df.iterrows():
        _draw_row(row, float(y_groups[idx]), is_summary=True)

    y_ticks = np.concatenate([y_causes, y_groups])
    y_labels = [
        f"{row['label']}  (N = {int(row['n_fires']):,})"
        for _, row in pd.concat([causes_df, groups_df], ignore_index=True).iterrows()
    ]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=9.2)
    for tick_lbl, lbl_text in zip(ax.get_yticklabels(), y_labels):
        if "(Pooled)" in lbl_text:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(TEXT_COLOR)

    ax.set_xlim(-0.62, 0.50)
    ax.set_xticks([-0.6, -0.4, -0.2, 0.0, 0.2])
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel(
        r"Correlation between $\log_{10}$(Area-Weighted Pop. Density) and $\log_{10}$(Burned Area)",
        fontsize=10.5,
        fontweight="bold",
        labelpad=7,
    )

    ax.text(
        r_pooled - 0.015,
        y_causes[0] + 0.56,
        f"Pooled r = {r_pooled:+.3f}",
        ha="right",
        va="center",
        fontsize=8.5,
        color=ACCENT_PRIMARY,
        fontweight="bold",
    )

    omni_txt = (
        f"Omnibus Heterogeneity (N ≥ {omni['min_n']}, k = {omni['n_causes']}):\n"
        f"  Q = {omni['Q']:.2f}, df = {omni['df']}, p = {omni['p']:.2e}\n"
        f"Anthro vs. Nat/Unk (Pooled):\n"
        f"  z = {gdiff['z']:+.2f}, p = {gdiff['p']:.2e}\n"
        f"  (Simpson's Paradox)"
    )
    ax.text(
        -0.60,
        y_causes[0] + 0.25,
        omni_txt,
        ha="left",
        va="top",
        fontsize=8.0,
        color=TEXT_COLOR,
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#f8fafc", edgecolor=GRID_COLOR, linewidth=0.9),
        zorder=6,
    )

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color=COLOR_ANTHROPOGENIC, lw=1.9, ms=6.4, label="Anthropogenic"),
        plt.Line2D([0], [0], marker="o", color=COLOR_LIGHTNING, lw=1.9, ms=6.4, label="Lightning (Natural)"),
        plt.Line2D([0], [0], marker="o", color=COLOR_UNKNOWN_MISC, lw=1.9, ms=6.4, label="Unknown / Misc."),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.014, 0.72),
        frameon=True,
        framealpha=0.95,
        fontsize=8.3,
        handlelength=1.6,
        borderpad=0.45,
    )

    fig.suptitle(
        "Fire Size vs. Burned-Area Population Density Correlation by Ignition Source",
        x=0.04,
        y=0.955,
        ha="left",
        fontsize=14.2,
        fontweight="bold",
        color=TEXT_COLOR,
    )
    fig.text(
        0.04,
        0.910,
        (
            f"California Fire–Population Dataset (1990–2025, N = {len(df):,} events; causes with N ≥ {FOREST_MIN_N})  |  "
            "Pearson r (log10–log10) with 95% Fisher-z confidence intervals."
        ),
        ha="left",
        fontsize=8.9,
        color=MUTED_TEXT,
    )
    fig.text(
        0.04,
        0.022,
        (
            "Notes: Significance markers (* p < 0.05, ** p < 0.01, *** p < 0.001) test H0: r = 0; 14 zero-density perimeters excluded. "
            "Includes 17 Confirmed/High 2020–2025 cause backfills.\n"
            "Simpson's Paradox: Natural/Unknown pooled r is more negative than any constituent cause because low-density, larger Lightning fires are pooled with higher-density, smaller Unknown/Misc fires."
        ),
        ha="left",
        fontsize=7.8,
        color=MUTED_TEXT,
        linespacing=1.35,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=LIGHT_BG)
    plt.close(fig)
    logger.info("Saved standalone size-density correlation forest plot to %s", out_path)
    return out_path


def run_size_density_correlation_plot(
    data_dir: Path = DATA_DIR,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    tables_dir: Path = DEFAULT_TABLES_DIR,
    fig_stem: str = "fig04_wildfire_size_density_correlation_by_cause",
) -> dict:
    figures_dir = Path(figures_dir)
    tables_dir = Path(tables_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    df = load_fire2pop_data(data_dir)
    bundle = compute_size_density_correlations(df)
    csv_path = tables_dir / "cause_size_density_correlations.csv"
    bundle["summary_df"].to_csv(csv_path, index=False)
    fig_path = plot_size_density_correlation_forest(df, bundle, figures_dir / f"{fig_stem}.png")
    return {
        "n_events": len(df),
        "summary_csv": str(csv_path),
        "figure_png": str(fig_path),
        "omnibus": bundle["omnibus"],
        "group_diff": bundle["group_diff"],
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    print(json.dumps(run_size_density_correlation_plot(), indent=2, default=str))
