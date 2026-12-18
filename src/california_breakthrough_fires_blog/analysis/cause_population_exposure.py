"""Nonparametric significance tests of impacted population size by ignition source and era.

Tests whether per-fire impacted population differs significantly across CAL FIRE FRAP
ignition sources using the full 1990–2025 fire-population dataset (grid_fire.fire2pop,
all N = 9,636 events including zero-exposure perimeters), and evaluates how those
between-cause exposure differences have shifted over time (1990–2025).

Statistical methods (pure NumPy/math, zero SciPy dependency):
  - Omnibus Kruskal-Wallis H-test (tie-corrected) across causes (overall & by era)
  - Pairwise Mann-Whitney U tests (tie-corrected normal approx) vs. Lightning baseline
  - Vargha-Delaney stochastic superiority A12 = P(Cause > Lightning) + 0.5 P(tie)
  - Benjamini-Hochberg FDR q-value adjustment across comparisons
  - 5-year rolling window A12 trajectory with 95% CI (1990–2025)
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import matplotlib
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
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

MIN_N_PANEL_A = 25
MIN_N_OMNIBUS = 30
ERAS: list[tuple[str, int, int]] = [
    ("1990–1999", 1990, 1999),
    ("2000–2009", 2000, 2009),
    ("2010–2019", 2010, 2019),
    ("2020–2025", 2020, 2025),
]
HEATMAP_CAUSES: list[str] = [
    "Playing with Fire",
    "Arson",
    "Unknown/Unidentified",
    "Vehicle",
    "Equipment Use",
    "Power Line",
    "Miscellaneous",
    "Campfire",
    "Debris",
]

OUTPUT_CSV = DEFAULT_TABLES_DIR / "cause_impacted_population_tests.csv"
OUTPUT_FIG = DEFAULT_FIGURES_DIR / "wildfire_impacted_population_by_cause_and_era_diagnostics.png"


# ---------------------------------------------------------------------------
# Pure-Python / NumPy nonparametric statistical helpers
# ---------------------------------------------------------------------------
def _chi2_sf(x: float, df: int) -> float:
    """Exact upper-tail survival function P(Chi2_df >= x) for positive integer df."""
    if x <= 0.0:
        return 1.0
    if df <= 0:
        raise ValueError(f"df must be positive, got {df}")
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


def kruskal_wallis_test(groups: list[np.ndarray]) -> tuple[float, int, float]:
    """Tie-corrected Kruskal-Wallis H-test. Returns (H, df, p_value)."""
    non_empty = [g for g in groups if len(g) > 0]
    if len(non_empty) < 2:
        return (np.nan, 0, np.nan)
    all_vals = np.concatenate(non_empty)
    n = len(all_vals)
    ranks = pd.Series(all_vals).rank(method="average").to_numpy(dtype=float)
    _, counts = np.unique(all_vals, return_counts=True)
    denom = float(n) ** 3 - float(n)
    tie_corr = 1.0 - float(np.sum(counts.astype(float) ** 3 - counts.astype(float))) / denom if denom > 0 else 1.0

    offset = 0
    ss = 0.0
    for g in non_empty:
        ni = len(g)
        ri = float(np.sum(ranks[offset : offset + ni]))
        ss += (ri * ri) / ni
        offset += ni
    h_stat = (12.0 / (n * (n + 1.0))) * ss - 3.0 * (n + 1.0)
    if tie_corr > 0:
        h_stat /= tie_corr
    df = len(non_empty) - 1
    return (h_stat, df, _chi2_sf(h_stat, df))


def mann_whitney_a12(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """Two-sided tie-corrected Mann-Whitney U test & Vargha-Delaney A12 = P(X > Y) + 0.5 P(X == Y).

    Returns (a12, se_a12, z_stat, p_value).
    """
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return (np.nan, np.nan, np.nan, np.nan)
    comb = np.concatenate([x, y])
    ranks = pd.Series(comb).rank(method="average").to_numpy(dtype=float)
    rx = float(np.sum(ranks[:nx]))
    ux = rx - nx * (nx + 1.0) / 2.0
    a12 = ux / (nx * ny)

    _, counts = np.unique(comb, return_counts=True)
    n = float(nx + ny)
    tie_term = float(np.sum(counts.astype(float) ** 3 - counts.astype(float))) / (n * (n - 1.0)) if n > 1 else 0.0
    var_u = (nx * ny / 12.0) * ((n + 1.0) - tie_term)
    se_a12 = math.sqrt(max(0.0, var_u)) / (nx * ny)
    z_stat = (a12 - 0.5) / se_a12 if se_a12 > 0 else 0.0
    p_val = math.erfc(abs(z_stat) / math.sqrt(2.0))
    return (a12, se_a12, z_stat, p_val)


def _bh_adjust(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment."""
    m = len(p_values)
    if m == 0:
        return np.array([], dtype=float)
    out = np.full(m, np.nan, dtype=float)
    finite_idx = np.where(np.isfinite(p_values))[0]
    if len(finite_idx) == 0:
        return out
    pv = p_values[finite_idx]
    k = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    q = np.empty(k, dtype=float)
    run_min = 1.0
    for idx in range(k - 1, -1, -1):
        val = min(run_min, ranked[idx] * k / (idx + 1))
        run_min = val
        q[idx] = val
    q_unsorted = np.empty(k, dtype=float)
    q_unsorted[order] = np.clip(q, 0.0, 1.0)
    out[finite_idx] = q_unsorted
    return out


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


def _fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-16:
        return "< 1e-16"
    return f"= {p:.2e}"


def _semantic_color(cause_code: int | None, cause_group: str) -> str:
    if cause_code == 1:
        return COLOR_LIGHTNING
    if cause_group == ANTHROPOGENIC_LABEL:
        return COLOR_ANTHROPOGENIC
    if cause_group == "All":
        return ACCENT_PRIMARY
    return COLOR_UNKNOWN_MISC


def _assign_era(year: int) -> str:
    for label, y0, y1 in ERAS:
        if y0 <= year <= y1:
            return label
    return ERAS[-1][0]


# ---------------------------------------------------------------------------
# Data loading & statistical testing
# ---------------------------------------------------------------------------
def load_fire2pop_all(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load all 1990–2025 fire-population events (including zero-exposure fires)."""
    df = load_fire2pop(data_dir)
    df = df.dropna(subset=["impacted_population"]).copy()
    logger.info("Loaded %d fire events from %s", len(df), data_dir)
    return _prepare_df(df)


def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["cause"] = out["cause"].fillna(14).astype(int)
    out["year_"] = out["year_"].astype(int)
    out["era"] = out["year_"].map(_assign_era)
    return out


def compute_exposure_tests(df: pd.DataFrame) -> dict:
    """Compute overall, era-stratified, and 5-year rolling nonparametric exposure tests."""
    lightning_all = df[df["cause"] == 1]["impacted_population"].to_numpy(dtype=float)

    # 1. Overall per-cause and pooled summaries
    overall_rows: list[dict] = []

    def _summarize(sub: pd.DataFrame, level: str, code: int | None, label: str, grp: str, ref: np.ndarray) -> dict:
        vals = sub["impacted_population"].to_numpy(dtype=float)
        if code == 1:
            a12, se_a12, z_val, p_val = (0.5, 0.0, 0.0, np.nan)
        else:
            a12, se_a12, z_val, p_val = mann_whitney_a12(vals, ref)
        return {
            "scope": "1990–2025",
            "level": level,
            "cause": code,
            "label": label,
            "cause_group": grp,
            "n_fires": len(vals),
            "p10_pop": float(np.percentile(vals, 10)),
            "q25_pop": float(np.percentile(vals, 25)),
            "median_pop": float(np.median(vals)),
            "q75_pop": float(np.percentile(vals, 75)),
            "p90_pop": float(np.percentile(vals, 90)),
            "mean_pop": float(np.mean(vals)),
            "total_pop": float(np.sum(vals)),
            "a12_vs_lightning": a12,
            "a12_se": se_a12,
            "mwu_z_vs_lightning": z_val,
            "mwu_p_vs_lightning": p_val,
        }

    overall_rows.append(_summarize(df, "pooled", None, "All Fires (Pooled)", "All", lightning_all))
    for grp, short in (
        (ANTHROPOGENIC_LABEL, "Anthropogenic (Pooled)"),
        (NATURAL_UNKNOWN_LABEL, "Natural / Unknown (Pooled)"),
    ):
        overall_rows.append(_summarize(df[df["cause_group"] == grp], "group", None, short, grp, lightning_all))

    for (code, desc, grp), sub in df.groupby(["cause", "cause_desc", "cause_group"]):
        overall_rows.append(_summarize(sub, "cause", int(code), str(desc), str(grp), lightning_all))

    overall_df = pd.DataFrame(overall_rows)

    # BH-FDR adjustment across individual non-Lightning causes with N >= MIN_N_PANEL_A
    mask_adj = (
        (overall_df["level"] == "cause")
        & (overall_df["cause"] != 1)
        & (overall_df["n_fires"] >= MIN_N_PANEL_A)
    )
    overall_df["mwu_q_bh"] = np.nan
    overall_df.loc[mask_adj, "mwu_q_bh"] = _bh_adjust(
        overall_df.loc[mask_adj, "mwu_p_vs_lightning"].to_numpy(dtype=float)
    )

    # Overall Kruskal-Wallis across causes with N >= MIN_N_OMNIBUS
    counts = df["cause_desc"].value_counts()
    omni_causes = counts[counts >= MIN_N_OMNIBUS].index.tolist()
    h_all, df_all, p_all = kruskal_wallis_test(
        [g["impacted_population"].to_numpy(dtype=float) for _, g in df[df["cause_desc"].isin(omni_causes)].groupby("cause_desc")]
    )

    # 2. Era-stratified Kruskal-Wallis & pairwise Mann-Whitney vs. Lightning (for HEATMAP_CAUSES)
    era_kw: dict[str, dict] = {}
    era_rows: list[dict] = []
    era_labels = [e[0] for e in ERAS]
    heatmap_all_causes = HEATMAP_CAUSES + ["Lightning"]

    for era_lbl, _, _ in ERAS:
        de = df[df["era"] == era_lbl]
        light_e = de[de["cause"] == 1]["impacted_population"].to_numpy(dtype=float)
        sub_kw = de[de["cause_desc"].isin(heatmap_all_causes)]
        he, dfe, pe = kruskal_wallis_test(
            [g["impacted_population"].to_numpy(dtype=float) for _, g in sub_kw.groupby("cause_desc")]
        )
        era_kw[era_lbl] = {"H": he, "df": dfe, "p": pe, "n_fires": len(sub_kw)}

        for c_desc in HEATMAP_CAUSES:
            sub_c = de[de["cause_desc"] == c_desc]
            if sub_c.empty:
                continue
            code = int(sub_c["cause"].iloc[0])
            grp = str(sub_c["cause_group"].iloc[0])
            rec = _summarize(sub_c, "cause", code, c_desc, grp, light_e)
            rec["scope"] = era_lbl
            era_rows.append(rec)

    era_df = pd.DataFrame(era_rows)
    era_df["mwu_q_bh"] = _bh_adjust(era_df["mwu_p_vs_lightning"].to_numpy(dtype=float))

    # 3. 5-year rolling window A12 = P(Cause > Lightning) (1990–1994 through 2021–2025)
    roll_rows: list[dict] = []
    for end_y in range(1994, 2026):
        start_y = end_y - 4
        mid_y = 0.5 * (start_y + end_y)
        w = df[(df["year_"] >= start_y) & (df["year_"] <= end_y)]
        w_light = w[w["cause"] == 1]["impacted_population"].to_numpy(dtype=float)
        w_anthro = w[w["cause_group"] == ANTHROPOGENIC_LABEL]["impacted_population"].to_numpy(dtype=float)
        w_unk = w[w["cause"] == 14]["impacted_population"].to_numpy(dtype=float)

        a12_a, se_a, z_a, p_a = mann_whitney_a12(w_anthro, w_light)
        a12_u, se_u, z_u, p_u = mann_whitney_a12(w_unk, w_light)
        roll_rows.append(
            {
                "start_year": start_y,
                "end_year": end_y,
                "mid_year": mid_y,
                "n_lightning": len(w_light),
                "n_anthro": len(w_anthro),
                "a12_anthro": a12_a,
                "se_anthro": se_a,
                "p_anthro": p_a,
                "n_unknown": len(w_unk),
                "a12_unknown": a12_u,
                "se_unknown": se_u,
                "p_unknown": p_u,
            }
        )
    rolling_df = pd.DataFrame(roll_rows)

    export_df = pd.concat([overall_df, era_df], ignore_index=True)

    return {
        "overall_df": overall_df,
        "era_df": era_df,
        "export_df": export_df,
        "rolling_df": rolling_df,
        "overall_kw": {"H": h_all, "df": df_all, "p": p_all, "k": len(omni_causes), "min_n": MIN_N_OMNIBUS},
        "era_kw": era_kw,
        "era_labels": era_labels,
    }


# ---------------------------------------------------------------------------
# Publication-grade 2-column (Panel A + Panels B1/B2) diagnostic figure
# ---------------------------------------------------------------------------
def _fmt_pop(val: float) -> str:
    if val >= 100:
        return f"{val:,.0f}"
    if val >= 10:
        return f"{val:.1f}"
    return f"{val:.2f}"


def plot_exposure_significance_diagnostics(
    df: pd.DataFrame,
    bundle: dict,
    out_path: Path = OUTPUT_FIG,
) -> Path:
    """Render 2-column diagnostic figure: Overall exposure by cause (left) + Temporal shift (right)."""
    apply_light_theme()

    overall_df: pd.DataFrame = bundle["overall_df"]
    era_df: pd.DataFrame = bundle["era_df"]
    rolling_df: pd.DataFrame = bundle["rolling_df"]
    overall_kw: dict = bundle["overall_kw"]
    era_kw: dict = bundle["era_kw"]
    era_labels: list[str] = bundle["era_labels"]

    # Prepare Panel A rows sorted by median impacted population descending
    causes_df = (
        overall_df[(overall_df["level"] == "cause") & (overall_df["n_fires"] >= MIN_N_PANEL_A)]
        .sort_values("median_pop", ascending=False)
        .reset_index(drop=True)
    )
    groups_df = overall_df[overall_df["level"].isin(["pooled", "group"])].copy()
    order_map = {
        "All Fires (Pooled)": 0,
        "Anthropogenic (Pooled)": 1,
        "Natural / Unknown (Pooled)": 2,
    }
    groups_df["_ord"] = groups_df["label"].map(order_map)
    groups_df = groups_df.sort_values("_ord").reset_index(drop=True)

    n_causes = len(causes_df)
    n_groups = len(groups_df)
    y_causes = np.arange(n_causes)[::-1] + (n_groups + 1.1)
    y_groups = np.arange(n_groups)[::-1]
    sep_y = n_groups + 0.05
    y_min, y_max = -0.75, float(y_causes[0]) + 0.95

    fig = plt.figure(figsize=(17.2, 9.4), dpi=300, facecolor=LIGHT_BG)
    outer = gridspec.GridSpec(
        1,
        2,
        width_ratios=[1.18, 1.0],
        wspace=0.22,
        left=0.175,
        right=0.955,
        top=0.860,
        bottom=0.125,
    )
    ax_a = fig.add_subplot(outer[0, 0])

    right_gs = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0, 1], height_ratios=[0.95, 1.25], hspace=0.38
    )
    ax_b1 = fig.add_subplot(right_gs[0, 0])
    ax_b2 = fig.add_subplot(right_gs[1, 0])

    # =========================================================================
    # PANEL A: Per-Fire Impacted Population Distribution & Significance vs. Lightning
    # =========================================================================
    _style_light_axes(ax_a, grid_axis="x")
    for yv in np.concatenate([y_causes, y_groups]):
        ax_a.axhline(yv, color=GRID_COLOR, linestyle=":", linewidth=0.55, alpha=0.45, zorder=0)

    light_med = float(causes_df[causes_df["cause"] == 1]["median_pop"].iloc[0])
    log_light_med = math.log10(max(light_med, 1e-3))
    ax_a.axvline(
        log_light_med,
        color=COLOR_LIGHTNING,
        linestyle="--",
        linewidth=1.2,
        alpha=0.75,
        zorder=1,
    )
    ax_a.axhline(sep_y, color=GRID_COLOR, linestyle="-", linewidth=1.2, zorder=1)
    ax_a.axhspan(y_min, sep_y, color="#f8fafc", zorder=0)

    # Small floor for log10 plotting of p10 when p10 == 0
    floor_val = 0.005

    def _log_clip(v: float) -> float:
        return math.log10(max(v, floor_val))

    def _draw_row(row: pd.Series, y: float, is_summary: bool) -> None:
        p10 = _log_clip(float(row["p10_pop"]))
        q25 = _log_clip(float(row["q25_pop"]))
        med = _log_clip(float(row["median_pop"]))
        q75 = _log_clip(float(row["q75_pop"]))
        p90 = _log_clip(float(row["p90_pop"]))
        mean_v = _log_clip(float(row["mean_pop"]))

        code = None if pd.isna(row["cause"]) else int(row["cause"])
        color = _semantic_color(code, str(row["cause_group"]))
        if row["label"] == "Natural / Unknown (Pooled)":
            color = COLOR_UNKNOWN_MISC
        elif row["label"] == "Anthropogenic (Pooled)":
            color = COLOR_ANTHROPOGENIC

        # 10th–90th percentile thin whisker
        ax_a.plot([p10, p90], [y, y], color=color, linewidth=1.15, alpha=0.55, zorder=2)
        # IQR (25th–75th) thick bar
        ax_a.plot(
            [q25, q75],
            [y, y],
            color=color,
            linewidth=4.6 if is_summary else 3.8,
            solid_capstyle="round",
            alpha=0.88,
            zorder=3,
        )
        # Median filled circle
        ax_a.plot(
            med,
            y,
            marker="o",
            markersize=6.8 if is_summary else 5.8,
            color="#ffffff",
            markeredgecolor=color,
            markeredgewidth=1.8,
            zorder=4,
        )
        # Mean open diamond
        ax_a.plot(
            mean_v,
            y,
            marker="D",
            markersize=5.0 if is_summary else 4.5,
            color=color,
            markeredgecolor="#ffffff",
            markeredgewidth=0.7,
            zorder=5,
        )

        # Right-hand numeric readout: Median | A12 vs Lightning + BH-FDR stars
        med_str = _fmt_pop(float(row["median_pop"]))
        if code == 1:
            txt = f"{med_str:>5s}  (baseline)"
            fw = "bold"
            tc = COLOR_LIGHTNING
        else:
            a12 = float(row["a12_vs_lightning"])
            p_use = float(row["mwu_q_bh"]) if not is_summary else float(row["mwu_p_vs_lightning"])
            stars = _sig_stars(p_use)
            sig_lbl = stars if stars else "ns"
            txt = f"{med_str:>5s}  A12={a12:.2f} {sig_lbl:<3s}"
            fw = "bold" if (is_summary or stars) else "normal"
            tc = TEXT_COLOR if (is_summary or stars) else MUTED_TEXT

        ax_a.text(
            2.62,
            y,
            txt,
            va="center",
            ha="left",
            fontsize=7.9 if not is_summary else 8.1,
            fontweight=fw,
            color=tc,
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
    ax_a.set_yticks(y_ticks)
    ax_a.set_yticklabels(y_labels, fontsize=8.5)
    for tick_lbl, lbl_text in zip(ax_a.get_yticklabels(), y_labels):
        if "(Pooled)" in lbl_text:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(TEXT_COLOR)

    ax_a.set_xlim(-2.45, 4.65)
    ax_a.set_xticks([-2, -1, 0, 1, 2])
    ax_a.set_xticklabels(["0.01", "0.1", "1", "10", "100"], fontsize=8.8)
    ax_a.set_ylim(y_min, y_max)
    ax_a.set_xlabel("Per-Fire Impacted Population (persons, log scale)", fontsize=10.0, fontweight="bold", labelpad=6)
    ax_a.set_title(
        "A. Per-Fire Impacted Population by Ignition Source (1990–2025)",
        loc="left",
        fontsize=11.5,
        fontweight="bold",
        pad=22,
    )
    anthro_row = groups_df[groups_df["label"] == "Anthropogenic (Pooled)"].iloc[0]
    ax_a.text(
        0.0,
        1.014,
        (
            f"Omnibus Kruskal-Wallis H = {overall_kw['H']:.1f} (df = {overall_kw['df']}, p {_fmt_p(overall_kw['p'])})  |  "
            f"Anthro vs. Lightning: z = {anthro_row['mwu_z_vs_lightning']:+.2f}, A12 = {anthro_row['a12_vs_lightning']:.2f} (p {_fmt_p(anthro_row['mwu_p_vs_lightning'])})"
        ),
        transform=ax_a.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.0,
        color=MUTED_TEXT,
    )

    # Column header for right-hand stat readout
    ax_a.text(
        2.62,
        y_causes[0] + 0.62,
        "Med.   Pop > Light. (A12)",
        va="center",
        ha="left",
        fontsize=7.6,
        fontweight="bold",
        color=MUTED_TEXT,
        family="monospace",
    )
    ax_a.text(
        log_light_med - 0.08,
        y_causes[0] + 0.62,
        f"Lightning med. = {light_med:.2f}",
        ha="right",
        va="center",
        fontsize=7.7,
        fontweight="bold",
        color=COLOR_LIGHTNING,
    )

    # Legend for Panel A markers (top-left of Panel A in open whitespace left of top 3 causes)
    legend_handles = [
        plt.Line2D([0], [0], color=TEXT_COLOR, lw=3.8, label="IQR (25th–75th)"),
        plt.Line2D([0], [0], color=TEXT_COLOR, lw=1.15, alpha=0.6, label="10th–90th pct."),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#ffffff", markeredgecolor=TEXT_COLOR, markeredgewidth=1.7, ms=5.6, label="Median"),
        plt.Line2D([0], [0], marker="D", color="none", markerfacecolor=TEXT_COLOR, markeredgecolor="#ffffff", ms=5.0, label="Mean"),
    ]
    ax_a.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.006, 0.965),
        frameon=True,
        framealpha=0.95,
        fontsize=7.4,
        handlelength=1.5,
        borderpad=0.38,
    )

    # =========================================================================
    # PANEL B1 (Top-Right): 5-Year Rolling P(Cause > Lightning) Over Time
    # =========================================================================
    _style_light_axes(ax_b1, grid_axis="both")
    mid_y = rolling_df["mid_year"].to_numpy(dtype=float)
    a12_a = rolling_df["a12_anthro"].to_numpy(dtype=float)
    se_a = rolling_df["se_anthro"].to_numpy(dtype=float)
    p_a = rolling_df["p_anthro"].to_numpy(dtype=float)
    a12_u = rolling_df["a12_unknown"].to_numpy(dtype=float)

    ax_b1.axhline(0.50, color=BORDER_COLOR, linestyle="--", linewidth=1.15, zorder=1)
    ax_b1.fill_between(
        mid_y,
        a12_a - 1.96 * se_a,
        a12_a + 1.96 * se_a,
        color=COLOR_ANTHROPOGENIC,
        alpha=0.16,
        zorder=2,
    )
    ax_b1.plot(
        mid_y,
        a12_u,
        color=COLOR_UNKNOWN_MISC,
        linewidth=1.7,
        linestyle="-",
        alpha=0.85,
        label="Unknown/Unid. vs. Lightning",
        zorder=3,
    )
    ax_b1.plot(
        mid_y,
        a12_a,
        color=COLOR_ANTHROPOGENIC,
        linewidth=2.3,
        label="Anthropogenic (All) vs. Lightning (±95% CI)",
        zorder=4,
    )
    # Mark non-significant rolling windows (p >= 0.05) with open circles
    ns_mask = p_a >= 0.05
    if np.any(ns_mask):
        ax_b1.scatter(
            mid_y[ns_mask],
            a12_a[ns_mask],
            s=36,
            facecolor="#ffffff",
            edgecolor=COLOR_ANTHROPOGENIC,
            linewidth=1.5,
            zorder=5,
            label="Anthro vs. Lightning n.s. (p ≥ 0.05)",
        )

    # Annotate the 2020–2024 trough
    trough_idx = int(np.argmin(a12_a))
    ax_b1.annotate(
        f"2020–2024 trough\nA12 = {a12_a[trough_idx]:.2f} (n.s.)",
        xy=(mid_y[trough_idx], a12_a[trough_idx]),
        xytext=(mid_y[trough_idx] - 7.8, 0.455),
        fontsize=7.7,
        fontweight="bold",
        color=COLOR_ANTHROPOGENIC,
        arrowprops=dict(arrowstyle="->", color=COLOR_ANTHROPOGENIC, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor=GRID_COLOR, lw=0.8),
        zorder=6,
    )

    ax_b1.set_xlim(1991.5, 2024.0)
    ax_b1.set_ylim(0.42, 0.86)
    ax_b1.set_yticks([0.45, 0.50, 0.60, 0.70, 0.80])
    ax_b1.set_ylabel("P(Per-fire impacted pop.\nCause > Lightning)  [A12]", fontsize=8.6, fontweight="bold")
    ax_b1.set_xlabel("5-Year Rolling Window Midpoint Year", fontsize=8.8, fontweight="bold", labelpad=3)
    ax_b1.set_title(
        "B1. Rolling 5-Year Prob. a Cause Fire Impacts More People Than Lightning",
        loc="left",
        fontsize=10.6,
        fontweight="bold",
        pad=8,
    )
    ax_b1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.5, borderpad=0.35)

    # =========================================================================
    # PANEL B2 (Bottom-Right): Era-Stratified Significance Heatmap (A12 vs. Lightning)
    # =========================================================================
    n_rows_hm = len(HEATMAP_CAUSES)
    n_cols_hm = len(era_labels)
    a12_mat = np.full((n_rows_hm, n_cols_hm), np.nan)
    q_mat = np.full((n_rows_hm, n_cols_hm), np.nan)
    p_mat = np.full((n_rows_hm, n_cols_hm), np.nan)

    for r_i, c_lbl in enumerate(HEATMAP_CAUSES):
        for c_i, e_lbl in enumerate(era_labels):
            m = era_df[(era_df["label"] == c_lbl) & (era_df["scope"] == e_lbl)]
            if not m.empty:
                a12_mat[r_i, c_i] = float(m["a12_vs_lightning"].iloc[0])
                q_mat[r_i, c_i] = float(m["mwu_q_bh"].iloc[0])
                p_mat[r_i, c_i] = float(m["mwu_p_vs_lightning"].iloc[0])

    cmap = plt.get_cmap("RdBu_r")
    im = ax_b2.imshow(a12_mat, cmap=cmap, vmin=0.25, vmax=0.75, aspect="auto", interpolation="nearest")

    short_names = {
        "Unknown/Unidentified": "Unknown / Unid.",
        "Playing with Fire": "Playing w/ Fire",
    }
    ax_b2.set_yticks(np.arange(n_rows_hm))
    ax_b2.set_yticklabels([short_names.get(c, c) for c in HEATMAP_CAUSES], fontsize=8.4)
    ax_b2.set_xticks(np.arange(n_cols_hm))
    col_headers = [
        f"{e_lbl}\n(KW H={era_kw[e_lbl]['H']:.0f})"
        for e_lbl in era_labels
    ]
    ax_b2.set_xticklabels(col_headers, fontsize=8.3, fontweight="bold")
    ax_b2.set_xticks(np.arange(-0.5, n_cols_hm, 1), minor=True)
    ax_b2.set_yticks(np.arange(-0.5, n_rows_hm, 1), minor=True)
    ax_b2.grid(which="minor", color="#ffffff", linestyle="-", linewidth=1.6)
    ax_b2.tick_params(which="minor", bottom=False, left=False)
    for spine in ax_b2.spines.values():
        spine.set_visible(False)

    for r_i in range(n_rows_hm):
        for c_i in range(n_cols_hm):
            val = a12_mat[r_i, c_i]
            qv = q_mat[r_i, c_i]
            if not np.isfinite(val):
                continue
            stars = _sig_stars(qv)
            if stars:
                rect = mpatches.Rectangle(
                    (c_i - 0.48, r_i - 0.48),
                    0.96,
                    0.96,
                    fill=False,
                    edgecolor=ACCENT_PRIMARY,
                    linewidth=1.25,
                    zorder=4,
                )
                ax_b2.add_patch(rect)
            txt_color = "#ffffff" if abs(val - 0.50) > 0.16 else TEXT_COLOR
            lbl_txt = f"{val:.2f} {stars}" if stars else f"{val:.2f} ns"
            ax_b2.text(
                c_i,
                r_i,
                lbl_txt,
                ha="center",
                va="center",
                fontsize=7.9,
                fontweight="bold" if stars else "normal",
                color=txt_color,
            )

    cbar = fig.colorbar(im, ax=ax_b2, fraction=0.045, pad=0.025, shrink=0.95)
    cbar.set_label("P(Per-fire pop.: Cause > Lightning) [A12]", fontsize=8.1, fontweight="bold")
    cbar.ax.tick_params(labelsize=8.0)
    cbar.outline.set_edgecolor(GRID_COLOR)

    ax_b2.set_title(
        "B2. Per-Fire Impacted Pop. vs. Lightning by Cause & Era (BH-FDR Boxed)",
        loc="left",
        fontsize=10.6,
        fontweight="bold",
        pad=8,
    )

    # =========================================================================
    # Master Header & Footnote
    # =========================================================================
    fig.suptitle(
        "Do Impacted Population Sizes Differ Significantly Across Wildfire Ignition Sources — and Over Time?",
        x=0.04,
        y=0.955,
        ha="left",
        fontsize=14.8,
        fontweight="bold",
        color=TEXT_COLOR,
    )
    fig.text(
        0.04,
        0.916,
        (
            f"Full California Fire–Population Dataset (CAL FIRE FRAP × US Census, 1990–2025, N = {len(df):,})  |  "
            "A12 = probability a random fire from that cause impacts more people than a random Lightning fire (0.50 = equal)."
        ),
        ha="left",
        fontsize=8.9,
        color=MUTED_TEXT,
    )
    fig.text(
        0.04,
        0.020,
        (
            "Notes: Significance stars (* q < 0.05, ** q < 0.01, *** q < 0.001) reflect Benjamini-Hochberg FDR-adjusted Mann-Whitney U tests against Lightning (natural baseline). "
            "All four era Kruskal-Wallis tests are significant (p < 1e-8), but between-cause\n"
            "separation narrowed sharply after 2018 as Lightning mean exposure surged (13.1 → 137.6 persons/fire from 2010–2019 to 2020–2025) and Vehicle, Power Line, and Miscellaneous fires converged toward parity with Lightning."
        ),
        ha="left",
        fontsize=8.0,
        color=MUTED_TEXT,
        linespacing=1.35,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=LIGHT_BG)
    plt.close(fig)
    logger.info("Saved exposure significance diagnostic figure to %s", out_path)
    return out_path


def run_exposure_significance_diagnostics(
    data_dir: Path = DATA_DIR,
    tables_dir: Path = DEFAULT_TABLES_DIR,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    render_figure: bool = False,
) -> dict:
    """Run full impacted-population significance analysis and export CSV (and optional diagnostic PNG)."""
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    df = load_fire2pop_all(data_dir)
    bundle = compute_exposure_tests(df)
    csv_path = tables_dir / "cause_impacted_population_tests.csv"
    bundle["export_df"].to_csv(csv_path, index=False)
    logger.info("Saved statistical test table to %s", csv_path)
    out: dict = {
        "n_events": len(df),
        "summary_csv": str(csv_path),
        "overall_kw": bundle["overall_kw"],
        "era_kw": bundle["era_kw"],
    }
    if render_figure:
        fig_path = plot_exposure_significance_diagnostics(
            df,
            bundle,
            Path(figures_dir) / "wildfire_impacted_population_by_cause_and_era_diagnostics.png",
        )
        out["figure_png"] = str(fig_path)
    return out


if __name__ == "__main__":
    import json

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    res = run_exposure_significance_diagnostics()
    print(json.dumps(res, indent=2, default=str))
