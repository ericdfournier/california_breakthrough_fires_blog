"""Stacked bubble timelines of California wildfires by ignition cause.

Provides two publication-grade light-theme figures backed by PostGIS:
1. Full historical record (1878–2025, N = 23,257 dated perimeters) sized by burned area (km²).
2. Paired 2000–2025 comparison (N = 8,077 perimeters) showing burned area (left) vs.
   estimated area-weighted impacted population (right) across identical ignition-cause rows.

In both figures, all minor ignition categories ranked below "Smoking" are combined into
a single grouped row ("Other Anthropogenic") listing every contained source, reducing
vertical height and increasing effective text size for page readability.
"""

from __future__ import annotations

import logging
import math
import textwrap
from pathlib import Path

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from california_breakthrough_fires_blog.config import (
    ANTHROPOGENIC_LABEL,
    DATA_DIR,
    DEFAULT_FIGURES_DIR,
)
from california_breakthrough_fires_blog.io import load_fire2pop, load_fire_perimeters
from california_breakthrough_fires_blog.plotting.figures import (
    ANTHRO_COLOR,
    GRID_COLOR,
    LIGHT_BG,
    MUTED_TEXT,
    NATURAL_COLOR,
    PANEL_BG,
    TEXT_COLOR,
    apply_light_theme,
)

matplotlib.use("Agg")

logger = logging.getLogger(__name__)

# Semantic palette for the 3 high-level cause groupings
COLOR_LIGHTNING = NATURAL_COLOR      # #0284c7 (Ocean Blue — natural ignition)
COLOR_UNKNOWN_MISC = "#64748b"       # Cool Slate — unknown / miscellaneous
COLOR_ANTHROPOGENIC = ANTHRO_COLOR   # #dc2626 (Crimson Red — anthropogenic)

# Synthetic cause code for the combined group below "Smoking"
OTHER_CAUSE_CODE = 999
OTHER_CAUSE_LABEL = "Other Anthropogenic"

# Bubble area scaling (points^2 per metric unit) and minimum visible dot floor
AREA_SCALE_PT2_PER_KM2 = 0.28
AREA_SCALE_PT2_PER_POP = 0.023
MIN_MARKER_AREA_PT2 = 2.0
LARGE_FIRE_PACK_THRESHOLD_KM2 = 15.0
LARGE_FIRE_PACK_THRESHOLD_POP = 200.0

# Figure geometry constants
FIG_WIDTH_FULL_IN = 16.5
ROW_HEIGHT_IN = 1.08
OTHER_ROW_HEIGHT_MULT = 1.75
X_MIN_YEAR = 1876.0
X_MAX_YEAR = 2027.5
Y_LIM = 1.15


def _cause_color(cause_code: int, cause_group: str) -> str:
    """Return semantic fill color for an ignition cause."""
    if cause_code == 1:
        return COLOR_LIGHTNING
    if cause_group == ANTHROPOGENIC_LABEL:
        return COLOR_ANTHROPOGENIC
    return COLOR_UNKNOWN_MISC


def _collapse_causes_below(
    df: pd.DataFrame,
    rank_col: str,
    anchor_desc: str = "Smoking",
) -> tuple[pd.DataFrame, list[str]]:
    """Combine all ignition causes ranked strictly below `anchor_desc` (by `rank_col` desc)
    into a single grouped category (`OTHER_CAUSE_CODE`, `OTHER_CAUSE_LABEL`).

    Returns (grouped_df, collapsed_cause_names).
    """
    totals = (
        df.groupby(["cause", "cause_desc"], as_index=False)[rank_col]
        .sum()
        .sort_values(rank_col, ascending=False)
        .reset_index(drop=True)
    )
    anchor_matches = totals.index[totals["cause_desc"] == anchor_desc].tolist()
    if not anchor_matches:
        return df.copy(), []

    anchor_idx = anchor_matches[0]
    below = totals.iloc[anchor_idx + 1 :]
    if below.empty:
        return df.copy(), []

    below_codes = set(below["cause"].astype(int).tolist())
    collapsed_names = below["cause_desc"].astype(str).tolist()

    out = df.copy()
    mask = out["cause"].isin(below_codes)
    out.loc[mask, "cause"] = OTHER_CAUSE_CODE
    out.loc[mask, "cause_desc"] = OTHER_CAUSE_LABEL
    out.loc[mask, "cause_group"] = ANTHROPOGENIC_LABEL
    return out, collapsed_names


def load_full_fire_perimeters(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, int]:
    """Load all dated CAL FIRE FRAP fire perimeters from bundled Parquet (1878–2025).

    Returns (dated_df, undated_count).
    """
    df = load_fire_perimeters(data_dir)
    df = df[df["burn_area_km2"].notna() & (df["burn_area_km2"] > 0)].copy()
    df = df.sort_values(
        ["year_", "alarm_date", "fire_id"],
        ascending=[True, True, True],
        na_position="last",
    ).reset_index(drop=True)
    undated_count = int(df["year_"].isna().sum())
    df = df.dropna(subset=["year_"]).copy()
    df["year_"] = df["year_"].astype(int)
    df["cause"] = df["cause"].fillna(14).astype(int)
    df["alarm_date"] = pd.to_datetime(df["alarm_date"], errors="coerce")

    rng = np.random.default_rng(42)
    frac_year = df["year_"].to_numpy(dtype=float)
    has_valid_alarm = df["alarm_date"].notna() & (df["alarm_date"].dt.year == df["year_"])
    doy = df.loc[has_valid_alarm, "alarm_date"].dt.day_of_year.to_numpy(dtype=float)
    is_leap = df.loc[has_valid_alarm, "alarm_date"].dt.is_leap_year.to_numpy()
    days_in_year = np.where(is_leap, 366.0, 365.0)
    frac_year[has_valid_alarm.to_numpy()] += (doy - 1.0) / days_in_year

    missing_mask = ~has_valid_alarm.to_numpy()
    frac_year[missing_mask] += rng.uniform(0.15, 0.85, size=int(missing_mask.sum()))
    df["frac_year"] = frac_year
    return df, undated_count


def load_fire2pop_events(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load all fire2pop events (1990–2025) with burned area (km²) and estimated impacted population."""
    df = load_fire2pop(data_dir)
    df = df[
        df["year_"].notna()
        & df["burn_area_km2"].notna()
        & (df["burn_area_km2"] > 0)
        & df["impacted_population"].notna()
    ].copy()
    df = df.sort_values(
        ["year_", "alarm_date", "fire_id"],
        ascending=[True, True, True],
        na_position="last",
    ).reset_index(drop=True)
    df["year_"] = df["year_"].astype(int)
    df["cause"] = df["cause"].fillna(14).astype(int)
    df["alarm_date"] = pd.to_datetime(df["alarm_date"], errors="coerce")

    rng = np.random.default_rng(42)
    frac_year = df["year_"].to_numpy(dtype=float)
    has_valid_alarm = df["alarm_date"].notna() & (df["alarm_date"].dt.year == df["year_"])
    doy = df.loc[has_valid_alarm, "alarm_date"].dt.day_of_year.to_numpy(dtype=float)
    is_leap = df.loc[has_valid_alarm, "alarm_date"].dt.is_leap_year.to_numpy()
    days_in_year = np.where(is_leap, 366.0, 365.0)
    frac_year[has_valid_alarm.to_numpy()] += (doy - 1.0) / days_in_year

    missing_mask = ~has_valid_alarm.to_numpy()
    frac_year[missing_mask] += rng.uniform(0.15, 0.85, size=int(missing_mask.sum()))
    df["frac_year"] = frac_year
    return df


def _compute_packed_y(
    x_vals: np.ndarray,
    metric_vals: np.ndarray,
    years: np.ndarray,
    ax_width_pt: float,
    ax_height_pt: float,
    seed: int,
    area_scale: float = AREA_SCALE_PT2_PER_KM2,
    pack_threshold: float = LARGE_FIRE_PACK_THRESHOLD_KM2,
    x_min: float = X_MIN_YEAR,
    x_max: float = X_MAX_YEAR,
) -> np.ndarray:
    """Compute vertical offsets in [-1, 1] combining beeswarm packing for large fires
    with density-scaled vertical jitter for small fires.
    """
    n = len(x_vals)
    y_out = np.zeros(n, dtype=float)
    if n == 0:
        return y_out

    rng = np.random.default_rng(seed)
    marker_s = np.maximum(metric_vals * area_scale, MIN_MARKER_AREA_PT2)
    radii_pt = np.sqrt(marker_s / math.pi)

    x_to_pt = ax_width_pt / (x_max - x_min)
    y_to_pt = ax_height_pt / (2.0 * Y_LIM)
    half_h_pt = 0.5 * ax_height_pt - 1.5

    small_mask = metric_vals < pack_threshold
    if np.any(small_mask):
        yr_series = pd.Series(years)
        yr_counts = yr_series.map(yr_series.value_counts()).to_numpy(dtype=float)
        density_scale = np.clip(np.sqrt(yr_counts / 25.0), 0.22, 0.84)
        small_idx = np.where(small_mask)[0]
        raw_jitter = rng.normal(loc=0.0, scale=0.45, size=len(small_idx))
        raw_jitter = np.clip(raw_jitter, -1.0, 1.0)
        y_out[small_idx] = raw_jitter * density_scale[small_idx]

    large_idx = np.where(~small_mask)[0]
    if len(large_idx) > 0:
        order = large_idx[np.argsort(-metric_vals[large_idx])]
        placed_x_pt: list[float] = []
        placed_y_pt: list[float] = []
        placed_r_pt: list[float] = []

        step_pt = 2.0
        for idx in order:
            x_pt = (x_vals[idx] - x_min) * x_to_pt
            r_pt = float(radii_pt[idx])
            max_y_pt = max(0.0, half_h_pt - r_pt)

            if max_y_pt <= 0.5 or not placed_x_pt:
                best_y_pt = 0.0
            else:
                n_steps = int(max_y_pt // step_pt)
                candidates = [0.0]
                for k in range(1, n_steps + 1):
                    val = k * step_pt
                    candidates.append(val)
                    candidates.append(-val)

                px = np.asarray(placed_x_pt)
                py = np.asarray(placed_y_pt)
                pr = np.asarray(placed_r_pt)
                dx = np.abs(px - x_pt)
                near = dx < (pr + r_pt + 1.0)

                if not np.any(near):
                    best_y_pt = 0.0
                else:
                    nx, ny, nr = px[near], py[near], pr[near]
                    dx_near = nx - x_pt
                    min_dist = nr + r_pt + 0.6
                    best_y_pt = 0.0
                    best_penalty = float("inf")

                    for cand_y in candidates:
                        dists = np.hypot(dx_near, ny - cand_y)
                        overlaps = np.maximum(0.0, min_dist - dists)
                        max_ov = float(overlaps.max())
                        if max_ov == 0.0:
                            best_y_pt = cand_y
                            break
                        penalty = float(np.sum(overlaps**2)) + 0.02 * abs(cand_y)
                        if penalty < best_penalty:
                            best_penalty = penalty
                            best_y_pt = cand_y

            placed_x_pt.append(x_pt)
            placed_y_pt.append(best_y_pt)
            placed_r_pt.append(r_pt)
            y_out[idx] = best_y_pt / y_to_pt

    return y_out


def _draw_size_legend_box(
    fig: plt.Figure,
    rect: list[float],
    title: str,
    refs: list[int],
    labels: list[str],
    area_scale: float,
    title_fontsize: float = 11.5,
    label_fontsize: float = 11.0,
) -> None:
    """Draw a dedicated inset bubble-size legend box with guaranteed exact area scaling."""
    leg_ax = fig.add_axes(rect)
    leg_ax.set_facecolor("#f8fafc")
    for sp in leg_ax.spines.values():
        sp.set_color(GRID_COLOR)
        sp.set_linewidth(0.85)
    leg_ax.set_xticks([])
    leg_ax.set_yticks([])
    leg_ax.set_xlim(0.0, 1.0)
    leg_ax.set_ylim(0.0, 1.0)

    leg_ax.text(
        0.50,
        0.94,
        title,
        ha="center",
        va="top",
        fontsize=title_fontsize,
        fontweight="bold",
        color=TEXT_COLOR,
    )
    x_positions = [0.13, 0.34, 0.58, 0.85]
    for xpos, ref_val, lbl in zip(x_positions, refs, labels):
        leg_ax.scatter(
            [xpos],
            [0.49],
            s=[ref_val * area_scale],
            c="#cbd5e1",
            edgecolors=MUTED_TEXT,
            linewidths=0.95,
            alpha=0.75,
            clip_on=False,
        )
        leg_ax.text(
            xpos,
            0.04,
            lbl,
            ha="center",
            va="bottom",
            fontsize=label_fontsize,
            color=TEXT_COLOR,
        )


def _format_other_sources_lines(collapsed_names: list[str], width: int = 34) -> str:
    """Wrap the list of collapsed ignition source names cleanly for left-margin display."""
    joined = ", ".join(collapsed_names)
    return "\n".join(textwrap.wrap(joined, width=width))


def plot_cause_bubble_timeline(
    df: pd.DataFrame,
    undated_count: int = 0,
) -> plt.Figure:
    """Render the full-history (1878–2025) single-column stacked bubble timeline,
    combining all minor causes below Smoking into a single labeled group.
    """
    apply_light_theme()

    grouped_df, collapsed_names = _collapse_causes_below(df, rank_col="burn_area_km2", anchor_desc="Smoking")

    cause_summary = (
        grouped_df.groupby(["cause", "cause_desc", "cause_group"], as_index=False)
        .agg(
            n_fires=("fire_id", "count"),
            total_km2=("burn_area_km2", "sum"),
            max_km2=("burn_area_km2", "max"),
        )
        .reset_index(drop=True)
    )
    # Keep "Other Anthropogenic" at the very bottom; sort all individual causes descending
    cause_summary["is_other"] = cause_summary["cause"] == OTHER_CAUSE_CODE
    cause_summary = (
        cause_summary.sort_values(["is_other", "total_km2"], ascending=[True, False])
        .drop(columns=["is_other"])
        .reset_index(drop=True)
    )
    n_causes = len(cause_summary)

    height_ratios = [
        OTHER_ROW_HEIGHT_MULT if int(c) == OTHER_CAUSE_CODE else 1.0
        for c in cause_summary["cause"]
    ]

    header_in = 2.75
    footer_in = 1.48
    body_in = sum(height_ratios) * ROW_HEIGHT_IN
    fig_height_in = header_in + body_in + footer_in

    left_margin = 0.235
    right_margin = 0.982
    top_frac = 1.0 - (header_in / fig_height_in)
    bottom_frac = footer_in / fig_height_in

    fig, axes = plt.subplots(
        nrows=n_causes,
        ncols=1,
        figsize=(FIG_WIDTH_FULL_IN, fig_height_in),
        sharex=True,
        gridspec_kw={"hspace": 0.14, "height_ratios": height_ratios},
    )
    fig.subplots_adjust(
        left=left_margin,
        right=right_margin,
        top=top_frac,
        bottom=bottom_frac,
    )
    if n_causes == 1:
        axes = [axes]

    ax_width_pt = FIG_WIDTH_FULL_IN * (right_margin - left_margin) * 72.0

    for row_idx, (_, crow) in enumerate(cause_summary.iterrows()):
        ax = axes[row_idx]
        cause_code = int(crow["cause"])
        cause_desc = str(crow["cause_desc"])
        cause_group = str(crow["cause_group"])
        n_fires = int(crow["n_fires"])
        total_km2 = float(crow["total_km2"])
        color = _cause_color(cause_code, cause_group)
        ax_height_pt = (height_ratios[row_idx] * ROW_HEIGHT_IN) * 0.88 * 72.0

        sub = grouped_df[grouped_df["cause"] == cause_code].copy()
        x_vals = sub["frac_year"].to_numpy(dtype=float)
        area_km2 = sub["burn_area_km2"].to_numpy(dtype=float)
        years = sub["year_"].to_numpy(dtype=int)

        y_vals = _compute_packed_y(
            x_vals=x_vals,
            metric_vals=area_km2,
            years=years,
            ax_width_pt=ax_width_pt,
            ax_height_pt=ax_height_pt,
            seed=1000 + cause_code,
        )

        marker_s = np.maximum(area_km2 * AREA_SCALE_PT2_PER_KM2, MIN_MARKER_AREA_PT2)

        band_bg = "#f8fafc" if row_idx % 2 == 1 else PANEL_BG
        ax.set_facecolor(band_bg)
        ax.axhline(0.0, color="#e2e8f0", linewidth=0.8, zorder=1)

        small_mask = area_km2 < LARGE_FIRE_PACK_THRESHOLD_KM2
        if np.any(small_mask):
            ax.scatter(
                x_vals[small_mask],
                y_vals[small_mask],
                s=marker_s[small_mask],
                c=color,
                alpha=0.33,
                edgecolors="none",
                linewidths=0.0,
                zorder=2,
            )

        large_mask = ~small_mask
        if np.any(large_mask):
            large_idx = np.where(large_mask)[0]
            draw_order = large_idx[np.argsort(area_km2[large_idx])]
            ax.scatter(
                x_vals[draw_order],
                y_vals[draw_order],
                s=marker_s[draw_order],
                c=color,
                alpha=0.46,
                edgecolors=color,
                linewidths=0.8,
                zorder=3,
            )

        if crow["max_km2"] >= 650.0:
            top_pos = int(np.argmax(area_km2))
            top_name = str(sub.iloc[top_pos]["fire_name"] or "").strip().title()
            top_yr = int(years[top_pos])
            top_km2 = float(area_km2[top_pos])
            top_x = float(x_vals[top_pos])
            top_y = float(y_vals[top_pos])
            if top_name:
                dx_offset = -12.0 if top_x > 2010 else 6.5
                ha = "right" if dx_offset < 0 else "left"
                label_txt = f"{top_name} ({top_yr})\n{top_km2:,.0f} km²"
                ax.annotate(
                    label_txt,
                    xy=(top_x, top_y),
                    xytext=(top_x + dx_offset, 0.44 if top_y <= 0 else -0.44),
                    ha=ha,
                    va="center",
                    fontsize=11.5,
                    fontweight="bold",
                    color=TEXT_COLOR,
                    bbox=dict(
                        boxstyle="round,pad=0.25",
                        facecolor="#ffffff",
                        edgecolor=GRID_COLOR,
                        alpha=0.93,
                        linewidth=0.8,
                    ),
                    arrowprops=dict(
                        arrowstyle="-",
                        color=MUTED_TEXT,
                        linewidth=0.85,
                        shrinkA=2,
                        shrinkB=4,
                    ),
                    zorder=5,
                )

        ax.set_xlim(X_MIN_YEAR, X_MAX_YEAR)
        ax.set_ylim(-Y_LIM, Y_LIM)
        ax.set_yticks([])
        ax.grid(True, axis="x", which="major", color=GRID_COLOR, linestyle=":", linewidth=0.9, alpha=0.85, zorder=0)
        ax.grid(True, axis="x", which="minor", color="#e2e8f0", linestyle=":", linewidth=0.55, alpha=0.65, zorder=0)

        for spine_name in ("top", "right", "left"):
            ax.spines[spine_name].set_visible(False)
        ax.spines["bottom"].set_color("#e2e8f0" if row_idx < n_causes - 1 else "#94a3b8")
        ax.spines["bottom"].set_linewidth(0.8 if row_idx < n_causes - 1 else 1.2)

        # Left-margin cause title + summary stats (+ contained sources for Other Anthropogenic)
        if cause_code == OTHER_CAUSE_CODE and collapsed_names:
            ax.text(
                -0.015,
                0.88,
                cause_desc,
                transform=ax.transAxes,
                ha="right",
                va="center",
                fontsize=14.2,
                fontweight="bold",
                color=TEXT_COLOR,
            )
            ax.text(
                -0.015,
                0.70,
                f"n = {n_fires:,}  ·  {total_km2:,.0f} km²",
                transform=ax.transAxes,
                ha="right",
                va="center",
                fontsize=11.8,
                color=MUTED_TEXT,
            )
            ax.text(
                -0.015,
                0.29,
                _format_other_sources_lines(collapsed_names, width=36),
                transform=ax.transAxes,
                ha="right",
                va="center",
                fontsize=10.0,
                style="italic",
                color=MUTED_TEXT,
                linespacing=1.18,
            )
        else:
            ax.text(
                -0.015,
                0.63,
                cause_desc,
                transform=ax.transAxes,
                ha="right",
                va="center",
                fontsize=14.2,
                fontweight="bold",
                color=TEXT_COLOR,
            )
            ax.text(
                -0.015,
                0.26,
                f"n = {n_fires:,}  ·  {total_km2:,.0f} km²",
                transform=ax.transAxes,
                ha="right",
                va="center",
                fontsize=11.8,
                color=MUTED_TEXT,
            )

        ax.plot(
            [-0.006, -0.006],
            [0.12, 0.88],
            transform=ax.transAxes,
            color=color,
            linewidth=3.6,
            solid_capstyle="round",
            clip_on=False,
        )

        ax.xaxis.set_major_locator(mticker.MultipleLocator(10))
        ax.xaxis.set_minor_locator(mticker.MultipleLocator(5))
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%d"))
        if row_idx == 0:
            ax.tick_params(axis="x", which="major", top=True, labeltop=True, bottom=False, labelbottom=False, length=4.5, labelsize=12.8, colors=MUTED_TEXT)
            ax.tick_params(axis="x", which="minor", top=True, bottom=False, length=2.2, colors=GRID_COLOR)
        elif row_idx == n_causes - 1:
            ax.tick_params(axis="x", which="major", bottom=True, labelbottom=True, top=False, labeltop=False, length=5.5, labelsize=13.4, colors=TEXT_COLOR)
            ax.tick_params(axis="x", which="minor", bottom=True, top=False, length=2.8, colors=GRID_COLOR)
            ax.set_xlabel("Fire Burn Year (Alarm Date / Perimeter Year, 1878–2025)", fontsize=15.8, fontweight="bold", labelpad=10, color=TEXT_COLOR)
        else:
            ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False, labeltop=False)

    min_yr = int(df["year_"].min())
    max_yr = int(df["year_"].max())
    total_fires = len(df)
    total_area_km2 = float(df["burn_area_km2"].sum())

    header_x = 0.025
    fig.text(
        header_x,
        0.985,
        f"California Wildfire Burn-Area Timeline by Ignition Cause ({min_yr}–{max_yr})",
        fontsize=21.5,
        fontweight="bold",
        color=TEXT_COLOR,
        ha="left",
        va="top",
    )
    fig.text(
        header_x,
        0.955,
        (
            f"All dated CAL FIRE FRAP perimeters (N = {total_fires:,}; cumulative burned area = {total_area_km2:,.0f} km²; "
            f"{undated_count} undated excluded). Ordered by burned area descending."
        ),
        fontsize=12.8,
        color=MUTED_TEXT,
        ha="left",
        va="top",
    )

    color_handles = [
        mpatches.Patch(facecolor=COLOR_LIGHTNING, edgecolor=COLOR_LIGHTNING, alpha=0.75, label="Natural (Lightning)"),
        mpatches.Patch(facecolor=COLOR_ANTHROPOGENIC, edgecolor=COLOR_ANTHROPOGENIC, alpha=0.75, label="Anthropogenic"),
        mpatches.Patch(facecolor=COLOR_UNKNOWN_MISC, edgecolor=COLOR_UNKNOWN_MISC, alpha=0.75, label="Unknown / Miscellaneous"),
    ]
    fig.legend(
        handles=color_handles,
        loc="upper left",
        bbox_to_anchor=(header_x - 0.005, 0.916),
        ncol=3,
        frameon=False,
        fontsize=12.8,
        handlelength=1.3,
        columnspacing=1.5,
    )

    _draw_size_legend_box(
        fig,
        rect=[0.635, 0.862, right_margin - 0.635, 0.072],
        title="Bubble Area ∝ Burned Area  (min = 2 pt²)",
        refs=[50, 250, 1000, 4000],
        labels=["50 km²", "250 km²", "1,000 km²", "4,000 km²"],
        area_scale=AREA_SCALE_PT2_PER_KM2,
        title_fontsize=11.6,
        label_fontsize=11.0,
    )

    fig.text(
        header_x,
        0.008,
        (
            "Source: CAL FIRE FRAP 'California Fire Perimeters (all)' (EPSG:3310 equal-area km²). "
            "Horizontal position uses exact alarm_date when available and deterministic within-year placement otherwise.\n"
            "Vertical position packs medium/large fires (>=15 km²) via greedy beeswarm and spreads smaller fires around each centerline by annual density."
        ),
        fontsize=11.2,
        color=MUTED_TEXT,
        ha="left",
        va="bottom",
        linespacing=1.35,
    )

    return fig


def plot_paired_area_vs_population_bubble_timeline(df: pd.DataFrame) -> plt.Figure:
    """Render paired 2-column stacked bubble timelines (2000–2025):
    Left column = Burned Area (km²); Right column = Estimated Impacted Population.
    Combines all minor causes below Smoking into a single labeled group.
    """
    apply_light_theme()

    grouped_df, collapsed_names = _collapse_causes_below(df, rank_col="impacted_population", anchor_desc="Smoking")

    cause_summary = (
        grouped_df.groupby(["cause", "cause_desc", "cause_group"], as_index=False)
        .agg(
            n_fires=("fire_id", "count"),
            total_km2=("burn_area_km2", "sum"),
            max_km2=("burn_area_km2", "max"),
            total_pop=("impacted_population", "sum"),
            max_pop=("impacted_population", "max"),
        )
        .reset_index(drop=True)
    )
    cause_summary["is_other"] = cause_summary["cause"] == OTHER_CAUSE_CODE
    cause_summary = (
        cause_summary.sort_values(["is_other", "total_pop"], ascending=[True, False])
        .drop(columns=["is_other"])
        .reset_index(drop=True)
    )
    n_causes = len(cause_summary)

    height_ratios = [
        OTHER_ROW_HEIGHT_MULT if int(c) == OTHER_CAUSE_CODE else 1.0
        for c in cause_summary["cause"]
    ]

    fig_w = 20.0
    header_in = 3.25
    footer_in = 1.58
    body_in = sum(height_ratios) * ROW_HEIGHT_IN
    fig_h = header_in + body_in + footer_in

    left_margin = 0.200
    right_margin = 0.985
    wspace = 0.055
    top_frac = 1.0 - (header_in / fig_h)
    bottom_frac = footer_in / fig_h

    min_yr = int(df["year_"].min())
    max_yr = int(df["year_"].max())
    x_min_paired = float(min_yr) - 0.8
    x_max_paired = float(max_yr) + 1.2

    fig, axes = plt.subplots(
        nrows=n_causes,
        ncols=2,
        figsize=(fig_w, fig_h),
        sharex="col",
        gridspec_kw={"hspace": 0.14, "wspace": wspace, "height_ratios": height_ratios},
    )
    fig.subplots_adjust(
        left=left_margin,
        right=right_margin,
        top=top_frac,
        bottom=bottom_frac,
    )
    if n_causes == 1:
        axes = np.asarray([axes])

    col_span_frac = (right_margin - left_margin) / (2.0 + wspace)
    ax_width_pt = fig_w * col_span_frac * 72.0

    col_specs = [
        {
            "col_idx": 0,
            "col_name": "burn_area_km2",
            "scale": AREA_SCALE_PT2_PER_KM2,
            "pack_thresh": LARGE_FIRE_PACK_THRESHOLD_KM2,
            "annot_thresh": 600.0,
            "unit_fmt": lambda v: f"{v:,.0f} km²",
            "sum_fmt": lambda v: f"Σ {v:,.0f} km²",
            "seed_offset": 2000,
        },
        {
            "col_idx": 1,
            "col_name": "impacted_population",
            "scale": AREA_SCALE_PT2_PER_POP,
            "pack_thresh": LARGE_FIRE_PACK_THRESHOLD_POP,
            "annot_thresh": 8000.0,
            "unit_fmt": lambda v: f"{v:,.0f} pop",
            "sum_fmt": lambda v: f"Σ {v:,.0f} pop",
            "seed_offset": 3000,
        },
    ]

    for row_idx, (_, crow) in enumerate(cause_summary.iterrows()):
        cause_code = int(crow["cause"])
        cause_desc = str(crow["cause_desc"])
        cause_group = str(crow["cause_group"])
        n_fires = int(crow["n_fires"])
        color = _cause_color(cause_code, cause_group)
        band_bg = "#f8fafc" if row_idx % 2 == 1 else PANEL_BG
        ax_height_pt = (height_ratios[row_idx] * ROW_HEIGHT_IN) * 0.88 * 72.0

        sub = grouped_df[grouped_df["cause"] == cause_code].copy()
        x_vals = sub["frac_year"].to_numpy(dtype=float)
        years = sub["year_"].to_numpy(dtype=int)

        for spec in col_specs:
            cidx = spec["col_idx"]
            ax = axes[row_idx, cidx]
            vals = sub[spec["col_name"]].to_numpy(dtype=float)
            scale = spec["scale"]
            pack_thresh = spec["pack_thresh"]

            y_vals = _compute_packed_y(
                x_vals=x_vals,
                metric_vals=vals,
                years=years,
                ax_width_pt=ax_width_pt,
                ax_height_pt=ax_height_pt,
                seed=spec["seed_offset"] + cause_code,
                area_scale=scale,
                pack_threshold=pack_thresh,
                x_min=x_min_paired,
                x_max=x_max_paired,
            )
            marker_s = np.maximum(vals * scale, MIN_MARKER_AREA_PT2)

            ax.set_facecolor(band_bg)
            ax.axhline(0.0, color="#e2e8f0", linewidth=0.8, zorder=1)

            small_mask = vals < pack_thresh
            if np.any(small_mask):
                ax.scatter(
                    x_vals[small_mask],
                    y_vals[small_mask],
                    s=marker_s[small_mask],
                    c=color,
                    alpha=0.35,
                    edgecolors="none",
                    linewidths=0.0,
                    zorder=2,
                )

            large_mask = ~small_mask
            if np.any(large_mask):
                large_idx = np.where(large_mask)[0]
                draw_order = large_idx[np.argsort(vals[large_idx])]
                ax.scatter(
                    x_vals[draw_order],
                    y_vals[draw_order],
                    s=marker_s[draw_order],
                    c=color,
                    alpha=0.47,
                    edgecolors=color,
                    linewidths=0.8,
                    zorder=3,
                )

            max_val = float(vals.max()) if len(vals) else 0.0
            if max_val >= spec["annot_thresh"]:
                top_pos = int(np.argmax(vals))
                top_name = str(sub.iloc[top_pos]["fire_name"] or "").strip().title()
                top_yr = int(years[top_pos])
                top_x = float(x_vals[top_pos])
                top_y = float(y_vals[top_pos])
                if top_name:
                    dx_offset = -3.8 if top_x > 2014.0 else 3.4
                    ha = "right" if dx_offset < 0 else "left"
                    label_txt = f"{top_name} ({top_yr})\n{spec['unit_fmt'](max_val)}"
                    ax.annotate(
                        label_txt,
                        xy=(top_x, top_y),
                        xytext=(top_x + dx_offset, 0.45 if top_y <= 0 else -0.45),
                        ha=ha,
                        va="center",
                        fontsize=11.5,
                        fontweight="bold",
                        color=TEXT_COLOR,
                        bbox=dict(
                            boxstyle="round,pad=0.25",
                            facecolor="#ffffff",
                            edgecolor=GRID_COLOR,
                            alpha=0.93,
                            linewidth=0.8,
                        ),
                        arrowprops=dict(
                            arrowstyle="-",
                            color=MUTED_TEXT,
                            linewidth=0.85,
                            shrinkA=2,
                            shrinkB=4,
                        ),
                        zorder=5,
                    )

            row_sum = float(vals.sum())
            ax.text(
                0.008,
                0.93,
                spec["sum_fmt"](row_sum),
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=11.4,
                color=MUTED_TEXT,
                bbox=dict(facecolor=band_bg, edgecolor="none", pad=0.8, alpha=0.85),
                zorder=4,
            )

            ax.set_xlim(x_min_paired, x_max_paired)
            ax.set_ylim(-Y_LIM, Y_LIM)
            ax.set_yticks([])
            ax.grid(True, axis="x", which="major", color=GRID_COLOR, linestyle=":", linewidth=0.9, alpha=0.85, zorder=0)
            ax.grid(True, axis="x", which="minor", color="#e2e8f0", linestyle=":", linewidth=0.55, alpha=0.65, zorder=0)

            for spine_name in ("top", "right", "left"):
                ax.spines[spine_name].set_visible(False)
            ax.spines["bottom"].set_color("#e2e8f0" if row_idx < n_causes - 1 else "#94a3b8")
            ax.spines["bottom"].set_linewidth(0.8 if row_idx < n_causes - 1 else 1.2)

            ax.xaxis.set_major_locator(mticker.MultipleLocator(5))
            ax.xaxis.set_minor_locator(mticker.MultipleLocator(1))
            ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%d"))

            if row_idx == 0:
                ax.tick_params(axis="x", which="major", top=True, labeltop=True, bottom=False, labelbottom=False, length=4.5, labelsize=13.2, colors=MUTED_TEXT)
                ax.tick_params(axis="x", which="minor", top=True, bottom=False, length=2.2, colors=GRID_COLOR)
            elif row_idx == n_causes - 1:
                ax.tick_params(axis="x", which="major", bottom=True, labelbottom=True, top=False, labeltop=False, length=5.5, labelsize=13.8, colors=TEXT_COLOR)
                ax.tick_params(axis="x", which="minor", bottom=True, top=False, length=2.8, colors=GRID_COLOR)
                xlabel = (
                    f"Fire Burn Year — Burned Area ({min_yr}–{max_yr})"
                    if cidx == 0
                    else f"Fire Burn Year — Estimated Impacted Population ({min_yr}–{max_yr})"
                )
                ax.set_xlabel(xlabel, fontsize=16.0, fontweight="bold", labelpad=10, color=TEXT_COLOR)
            else:
                ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False, labeltop=False)

        ax_left = axes[row_idx, 0]
        if cause_code == OTHER_CAUSE_CODE and collapsed_names:
            ax_left.text(
                -0.026,
                0.88,
                cause_desc,
                transform=ax_left.transAxes,
                ha="right",
                va="center",
                fontsize=14.8,
                fontweight="bold",
                color=TEXT_COLOR,
            )
            ax_left.text(
                -0.026,
                0.70,
                f"n = {n_fires:,} fires",
                transform=ax_left.transAxes,
                ha="right",
                va="center",
                fontsize=12.4,
                color=MUTED_TEXT,
            )
            ax_left.text(
                -0.026,
                0.29,
                _format_other_sources_lines(collapsed_names, width=36),
                transform=ax_left.transAxes,
                ha="right",
                va="center",
                fontsize=10.2,
                style="italic",
                color=MUTED_TEXT,
                linespacing=1.18,
            )
        else:
            ax_left.text(
                -0.026,
                0.63,
                cause_desc,
                transform=ax_left.transAxes,
                ha="right",
                va="center",
                fontsize=14.8,
                fontweight="bold",
                color=TEXT_COLOR,
            )
            ax_left.text(
                -0.026,
                0.26,
                f"n = {n_fires:,} fires",
                transform=ax_left.transAxes,
                ha="right",
                va="center",
                fontsize=12.4,
                color=MUTED_TEXT,
            )

        ax_left.plot(
            [-0.011, -0.011],
            [0.12, 0.88],
            transform=ax_left.transAxes,
            color=color,
            linewidth=3.6,
            solid_capstyle="round",
            clip_on=False,
        )

    total_fires = len(df)
    total_km2 = float(df["burn_area_km2"].sum())
    total_pop = float(df["impacted_population"].sum())

    header_x = 0.022
    fig.text(
        header_x,
        0.986,
        f"California Wildfires by Ignition Cause ({min_yr}–{max_yr}): Burned Area vs. Impacted Population",
        fontsize=23.0,
        fontweight="bold",
        color=TEXT_COLOR,
        ha="left",
        va="top",
    )
    fig.text(
        header_x,
        0.958,
        (
            f"Paired comparison of the same {total_fires:,} CAL FIRE FRAP perimeters "
            f"(burned area = {total_km2:,.0f} km²; impacted population = {total_pop:,.0f} persons). "
            "Ordered by cumulative impacted population descending."
        ),
        fontsize=13.8,
        color=MUTED_TEXT,
        ha="left",
        va="top",
    )

    color_handles = [
        mpatches.Patch(facecolor=COLOR_LIGHTNING, edgecolor=COLOR_LIGHTNING, alpha=0.75, label="Natural (Lightning)"),
        mpatches.Patch(facecolor=COLOR_ANTHROPOGENIC, edgecolor=COLOR_ANTHROPOGENIC, alpha=0.75, label="Anthropogenic"),
        mpatches.Patch(facecolor=COLOR_UNKNOWN_MISC, edgecolor=COLOR_UNKNOWN_MISC, alpha=0.75, label="Unknown / Miscellaneous"),
    ]
    fig.legend(
        handles=color_handles,
        loc="upper left",
        bbox_to_anchor=(header_x - 0.004, 0.936),
        ncol=3,
        frameon=False,
        fontsize=13.8,
        handlelength=1.3,
        columnspacing=1.6,
    )

    pos_l = axes[0, 0].get_position()
    pos_r = axes[0, 1].get_position()

    fig.text(
        pos_l.x0,
        0.875,
        "A. Burned Area (km²)",
        fontsize=15.6,
        fontweight="bold",
        color=TEXT_COLOR,
        ha="left",
        va="center",
    )
    fig.text(
        pos_r.x0,
        0.875,
        "B. Impacted Population",
        fontsize=15.6,
        fontweight="bold",
        color=TEXT_COLOR,
        ha="left",
        va="center",
    )

    leg_w = 0.226
    leg_h = 0.060
    leg_y = 0.844
    _draw_size_legend_box(
        fig,
        rect=[pos_l.x1 - leg_w, leg_y, leg_w, leg_h],
        title="Bubble Area ∝ Burned Area (min = 2 pt²)",
        refs=[50, 250, 1000, 4000],
        labels=["50 km²", "250 km²", "1,000 km²", "4,000 km²"],
        area_scale=AREA_SCALE_PT2_PER_KM2,
        title_fontsize=11.2,
        label_fontsize=11.0,
    )
    _draw_size_legend_box(
        fig,
        rect=[pos_r.x1 - leg_w, leg_y, leg_w, leg_h],
        title="Bubble Area ∝ Impacted Pop (min = 2 pt²)",
        refs=[500, 2500, 10000, 50000],
        labels=["500", "2,500", "10,000", "50,000"],
        area_scale=AREA_SCALE_PT2_PER_POP,
        title_fontsize=11.2,
        label_fontsize=11.0,
    )

    fig.text(
        header_x,
        0.008,
        (
            f"Sources: CAL FIRE FRAP 'California Fire Perimeters (all)' (EPSG:3310) overlaid with temporally aligned US Census block-group populations ({min_yr}–{max_yr} Decennial & ACS 5-Year).\n"
            "Horizontal position uses exact alarm_date when available; vertical position packs medium/large events via greedy beeswarm and spreads smaller events by annual density."
        ),
        fontsize=11.8,
        color=MUTED_TEXT,
        ha="left",
        va="bottom",
        linespacing=1.35,
    )

    return fig


def render_cause_bubble_timeline(
    data_dir: Path = DATA_DIR,
    output_dir: Path = DEFAULT_FIGURES_DIR,
    stem: str = "fig01_wildfire_burn_area_bubble_timeline_by_cause",
) -> Path:
    """Load bundled Parquet data and save the full-history (1878–2025) stacked cause bubble timeline."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df, undated_count = load_full_fire_perimeters(data_dir)
    fig = plot_cause_bubble_timeline(df, undated_count=undated_count)
    out_path = out_dir / f"{stem}.png"
    fig.savefig(out_path, dpi=220, facecolor=LIGHT_BG)
    plt.close(fig)
    logger.info("Saved %s (%d dated fires, %d undated excluded)", out_path, len(df), undated_count)
    return out_path


def render_paired_cause_bubble_timeline(
    data_dir: Path = DATA_DIR,
    output_dir: Path = DEFAULT_FIGURES_DIR,
    stem: str = "wildfire_area_vs_population_bubble_timeline_by_cause_1990_2025",
) -> Path:
    """Load bundled Parquet data and save the paired 1990–2025 Burned Area vs. Impacted Population bubble timeline."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_fire2pop_events(data_dir)
    fig = plot_paired_area_vs_population_bubble_timeline(df)
    out_path = out_dir / f"{stem}.png"
    fig.savefig(out_path, dpi=220, facecolor=LIGHT_BG)
    plt.close(fig)
    logger.info("Saved %s (%d fires, %d–%d)", out_path, len(df), int(df["year_"].min()), int(df["year_"].max()))
    return out_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p1 = render_cause_bubble_timeline()
    print(f"Rendered: {p1}")
