"""Publication-grade light-theme Matplotlib/Seaborn visualizations for the report."""

from __future__ import annotations

import logging
import math
from pathlib import Path

import matplotlib
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from california_breakthrough_fires_blog.config import (
    ANTHROPOGENIC_LABEL,
    DATA_DIR,
    DEFAULT_FIGURES_DIR,
    DENSITY_BANDS,
    DENSITY_REGIMES,
    NATURAL_UNKNOWN_LABEL,
)
from california_breakthrough_fires_blog.io import (
    load_all_fires_annual,
    load_fire2pop,
)

matplotlib.use("Agg")

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Publication Light Theme (matching ladwp_climate Aug–Oct Heat Assessment)
# ---------------------------------------------------------------------------
LIGHT_BG = "#ffffff"
PANEL_BG = "#ffffff"
CARD_BG = "#ffffff"
GRID_COLOR = "#cbd5e1"
BORDER_COLOR = "#64748b"
TEXT_COLOR = "#0f172a"
MUTED_TEXT = "#475569"

ANTHRO_COLOR = "#dc2626"          # Crimson Red (bar charts)
NATURAL_COLOR = "#0284c7"         # Ocean Blue (bar charts)
VIOLIN_ANTHRO_COLOR = "#d97706"   # Rich Amber Gold (distinct from density bands on white)
VIOLIN_NATURAL_COLOR = "#7e22ce"  # Deep Royal Purple (distinct from density bands on white)
ACCENT_PRIMARY = "#0f172a"        # Deep Slate Ink (Pareto frontier / primary rolling trend)
ACCENT_BLUE = "#0284c7"           # Ocean Blue (primary cumulative / highlight)
ACCENT_ORANGE = "#ea580c"         # Burnt Orange (peak era highlight)
ACCENT_CRIMSON = "#dc2626"        # Crimson Red (secondary cumulative / callout)

# Density regime bands imported from grid_fire.config (DENSITY_BANDS / DENSITY_REGIMES):
# Wildland (<0.1), Rural (0.1-1), Exurban (1-10), Suburban (10-100), Urban (100-1,000), Dense Urban (1,000+)


def format_density_tick(log10_val: float) -> str:
    """Format a log10 population density tick as plain, non-scientific text."""
    exp = int(round(log10_val))
    val = 10.0**exp
    if exp < 0:
        return f"{val:.{-exp}f}"
    return f"{int(round(val)):,}"


def apply_light_theme() -> None:
    """Apply the publication light Matplotlib rcParams (matching ladwp_climate)."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "figure.titlesize": 15,
            "figure.titleweight": "bold",
            "figure.dpi": 300,
            "figure.facecolor": LIGHT_BG,
            "figure.edgecolor": LIGHT_BG,
            "savefig.facecolor": LIGHT_BG,
            "savefig.edgecolor": LIGHT_BG,
            "axes.facecolor": PANEL_BG,
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "axes.titlecolor": TEXT_COLOR,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "text.color": TEXT_COLOR,
            "grid.color": GRID_COLOR,
            "legend.facecolor": CARD_BG,
            "legend.edgecolor": GRID_COLOR,
            "legend.labelcolor": TEXT_COLOR,
        }
    )


def _style_light_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    """Apply consistent light-theme panel background, spines, ticks, and dotted grid."""
    ax.set_facecolor(PANEL_BG)
    ax.grid(True, axis=grid_axis, color=GRID_COLOR, linestyle=":", linewidth=0.8, alpha=0.75, zorder=0)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
        spine.set_linewidth(1.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors=TEXT_COLOR)


def identify_pareto(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute the upper-right Pareto frontier for 2D points (x, y)."""
    scores = np.column_stack((x, y))
    order = np.lexsort((-scores[:, 1], -scores[:, 0]))
    sorted_pts = scores[order]
    front = []
    max_y = -np.inf
    for pt in sorted_pts:
        if pt[1] > max_y:
            front.append(pt)
            max_y = pt[1]
    front_arr = np.array(front)
    front_arr = front_arr[np.argsort(front_arr[:, 0])]
    return np.vstack(
        [
            [scores[:, 0].min(), scores[:, 1].max()],
            front_arr,
            [scores[:, 0].max(), scores[:, 1].min()],
        ]
    )


def plot_wildfire_event_exposure_pareto(fire2pop: pd.DataFrame) -> plt.Figure:
    """Plot individual wildfire event area-weighted population density (x) vs total burned area (y)
    with Pareto front, year-of-occurrence plasma_r gradient, and major wildfire callouts."""
    apply_light_theme()
    df = fire2pop[
        (fire2pop["burn_area_km2"] > 0) & (fire2pop["area_weighted_pop_density_km2"] > 0)
    ].copy()
    df["year_"] = df["year_"].astype(int)
    df = df.sort_values("year_").reset_index(drop=True)

    x = np.log10(df["area_weighted_pop_density_km2"].to_numpy())
    y = np.log10(df["burn_area_km2"].to_numpy())
    yr_vals = df["year_"].to_numpy()
    df["lx"] = x
    df["ly"] = y
    pareto = identify_pareto(x, y)

    g = sns.jointplot(
        x=x,
        y=y,
        alpha=0.0,
        color="#64748b",
        height=10.5,
        marginal_kws={"bins": 40, "color": "#64748b", "edgecolor": LIGHT_BG, "alpha": 0.72},
        joint_kws={"s": 1, "edgecolor": "none", "zorder": 1},
    )
    g.fig.set_facecolor(LIGHT_BG)
    _style_light_axes(g.ax_joint, grid_axis="both")
    for marg_ax in (g.ax_marg_x, g.ax_marg_y):
        marg_ax.set_facecolor(PANEL_BG)
        for spine in marg_ax.spines.values():
            spine.set_color(GRID_COLOR)

    yr_min, yr_max = int(df["year_"].min()), int(df["year_"].max())
    sc = g.ax_joint.scatter(
        x,
        y,
        c=yr_vals,
        cmap="plasma_r",
        vmin=yr_min,
        vmax=yr_max,
        s=15,
        alpha=0.68,
        edgecolors="none",
        zorder=3,
    )

    g.ax_joint.plot(
        pareto[:, 0],
        pareto[:, 1],
        color=TEXT_COLOR,
        linestyle="--",
        linewidth=2.2,
        zorder=10,
        label="Pareto Frontier",
        path_effects=[pe.withStroke(linewidth=3.8, foreground=LIGHT_BG)],
    )

    y_lo = math.floor(y.min()) - 0.4
    y_hi = math.ceil(y.max()) + 0.7
    x_lo = -3.0
    x_hi = 5.0

    for x0, width, hex_col, regime_lbl in DENSITY_BANDS:
        rect = patches.Rectangle(
            (x0, y_lo),
            width,
            y_hi - y_lo,
            linewidth=0.5,
            edgecolor=hex_col,
            facecolor=hex_col,
            alpha=0.07,
            zorder=0,
        )
        g.ax_joint.add_patch(rect)
        x_vis_lo = max(x0, x_lo)
        x_vis_hi = min(x0 + width, x_hi)
        if x_vis_hi > x_vis_lo:
            xc = (x_vis_lo + x_vis_hi) / 2.0
            g.ax_joint.text(
                xc,
                y_hi - 0.15,
                regime_lbl,
                color=hex_col,
                fontsize=8.6,
                fontweight="bold",
                ha="center",
                va="top",
                path_effects=[pe.withStroke(linewidth=2.4, foreground=LIGHT_BG)],
                zorder=6,
            )

    # Identify exact fire-event Pareto frontier rows and annotate iconic events
    order = np.lexsort((-df["ly"].to_numpy(), -df["lx"].to_numpy()))
    max_y = -np.inf
    pf_rows = []
    for idx in order:
        row = df.iloc[idx]
        if row["ly"] > max_y:
            pf_rows.append(row)
            max_y = row["ly"]
    pf_df = pd.DataFrame(pf_rows)

    preferred_events = [
        ("AUGUST COMPLEX", 2020, "August Complex (2020)", (-0.75, 0.50), "right"),
        ("DIXIE", 2021, "Dixie (2021)", (0.12, 0.58), "center"),
        ("THOMAS", 2017, "Thomas (2017)", (0.52, 0.86), "center"),
        ("CEDAR", 2003, "Cedar (2003)", (1.05, 0.52), "left"),
        ("CAMP", 2018, "Camp (2018)", (1.02, 0.22), "left"),
        ("WOOLSEY", 2018, "Woolsey (2018)", (0.94, 0.04), "left"),
        ("PALISADES", 2025, "Palisades (2025)", (0.90, 0.14), "left"),
        ("EATON", 2025, "Eaton (2025)", (0.80, -0.16), "left"),
        ("TUNNEL", 1991, "Tunnel (1991)", (0.52, 0.08), "left"),
        ("OCEAN", 1992, "Ocean (1992)", (0.48, 0.06), "left"),
        ("HEACOCK", 2013, "Heacock (2013)", (0.46, 0.04), "left"),
        ("POINSETTIA", 2014, "Poinsettia (2014)", (0.65, 0.28), "left"),
        ("CAMPO", 2021, "Campo (2021)", (0.42, 0.08), "left"),
        ("TRAFALGAR CANYON", 2017, "Trafalgar Canyon (2017)", (0.18, -0.58), "center"),
    ]
    cmap_yr = matplotlib.colormaps["plasma_r"]
    norm_yr = matplotlib.colors.Normalize(vmin=yr_min, vmax=yr_max)
    for fname, fyr, disp_lbl, (dx, dy), ha in preferred_events:
        matches = pf_df[
            (pf_df["fire_name"].fillna("").str.upper().str.strip() == fname)
            & (pf_df["year_"] == fyr)
        ]
        if matches.empty:
            continue
        row = matches.iloc[0]
        px, py = float(row["lx"]), float(row["ly"])
        pt_color = cmap_yr(norm_yr(float(row["year_"])))
        g.ax_joint.scatter(
            [px], [py], s=68, color=pt_color, edgecolor=TEXT_COLOR, linewidth=1.35, zorder=11
        )
        g.ax_joint.annotate(
            disp_lbl,
            xy=(px, py),
            xytext=(px + dx, py + dy),
            fontsize=8.2,
            fontweight="bold",
            color=TEXT_COLOR,
            ha=ha,
            va="center",
            bbox={
                "boxstyle": "round,pad=0.24",
                "facecolor": CARD_BG,
                "edgecolor": TEXT_COLOR,
                "alpha": 0.95,
                "linewidth": 0.9,
            },
            arrowprops={"arrowstyle": "->", "color": TEXT_COLOR, "lw": 1.05, "alpha": 0.9},
            zorder=12,
        )

    g.ax_joint.set_xlim(x_lo, x_hi)
    g.ax_joint.set_ylim(y_lo, y_hi)

    xticks = np.arange(-3, 6, 1)
    g.ax_joint.set_xticks(xticks)
    g.ax_joint.set_xticklabels([format_density_tick(t) for t in xticks], fontsize=8.8, fontweight="bold", color=TEXT_COLOR)
    yticks = np.arange(math.ceil(y_lo), math.floor(y_hi) + 1, 1)
    g.ax_joint.set_yticks(yticks)
    g.ax_joint.set_yticklabels([format_density_tick(t) for t in yticks], fontsize=8.8, fontweight="bold", color=TEXT_COLOR)

    g.ax_joint.set_xlabel(
        "Area-Weighted Burned-Area Population Density [persons / km²]",
        fontsize=12,
        fontweight="bold",
        color=TEXT_COLOR,
        labelpad=8,
    )
    g.ax_joint.set_ylabel(
        "Total Wildfire Burned Area [km²]",
        fontsize=12,
        fontweight="bold",
        color=TEXT_COLOR,
        labelpad=8,
    )

    g.ax_joint.legend(
        loc="lower left",
        bbox_to_anchor=(0.018, 0.082),
        borderaxespad=0.0,
        frameon=True,
        facecolor=CARD_BG,
        edgecolor=GRID_COLOR,
        fontsize=9.0,
    )

    cax = g.ax_joint.inset_axes([0.020, 0.046, 0.26, 0.020])
    cbar = g.fig.colorbar(sc, cax=cax, orientation="horizontal")
    cbar.set_label("Fire Year", fontsize=8.4, fontweight="bold", color=TEXT_COLOR, labelpad=2.5)
    cbar.set_ticks([2000, 2005, 2010, 2015, 2020, yr_max])
    cbar.ax.tick_params(labelsize=7.6, colors=TEXT_COLOR, length=2.2, pad=1.5)
    cbar.outline.set_edgecolor(GRID_COLOR)
    cbar.outline.set_linewidth(0.8)

    g.fig.suptitle(
        f"California Wildfire Event Exposure Pareto Front ({yr_min}–{yr_max})",
        y=1.015,
        fontsize=14.5,
        fontweight="bold",
        color=TEXT_COLOR,
    )
    return g.fig



def _gaussian_kde_1d(
    values: np.ndarray,
    grid: np.ndarray,
    bw_adjust: float = 0.45,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute a 1D (optionally weighted) Gaussian KDE over `grid` using Silverman's rule."""
    n = len(values)
    if n == 0:
        return np.zeros_like(grid)
    if n == 1:
        bw = 0.25
    else:
        std = float(np.std(values, ddof=1))
        iqr = float(np.subtract(*np.percentile(values, [75, 25])))
        sigma = min(std, iqr / 1.34) if iqr > 0 else std
        if sigma <= 0:
            sigma = 0.25
        bw = max(0.12, 0.9 * sigma * (n ** (-0.2)) * bw_adjust)
    diff = (grid[:, None] - values[None, :]) / bw
    kernel = np.exp(-0.5 * diff * diff) / (bw * math.sqrt(2.0 * math.pi))
    if weights is None:
        return np.mean(kernel, axis=1)
    return kernel @ weights



def plot_envelope_expansion_by_regime(
    fire2pop: pd.DataFrame,
    weight_mode: str = "count",
) -> plt.Figure:
    """Compare Year-1 (2000) baseline vs. full-series (2000-2025) cumulative max envelope,
    stratified across Rural, Exurban, Suburban/Urban, and Dense Urban density regimes."""
    apply_light_theme()
    if weight_mode not in ("count", "burned_area", "impacted_population"):
        raise ValueError(f"Unsupported weight_mode: {weight_mode}")

    df = fire2pop[
        (fire2pop["area_weighted_pop_density_km2"] > 0) & (fire2pop["burn_area_km2"] > 0)
    ].copy()
    df["log10_density"] = np.log10(df["area_weighted_pop_density_km2"])
    df = df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["log10_density", "year_", "cause_group"]
    )
    df["year_"] = df["year_"].astype(int)

    years = sorted(df["year_"].unique())
    first_yr, last_yr = years[0], years[-1]
    x_lo, x_hi = -3.0, 5.0
    grid = np.linspace(x_lo, x_hi, 600)

    per_year_a: dict[int, np.ndarray] = {}
    per_year_n: dict[int, np.ndarray] = {}
    total_cum_pop = float(df["impacted_population"].sum()) or 1.0
    global_peak = 1e-9
    for yr in years:
        sub = df[df["year_"] == yr]
        sub_a = sub[sub["cause_group"] == ANTHROPOGENIC_LABEL]
        sub_n = sub[sub["cause_group"] == NATURAL_UNKNOWN_LABEL]
        a_vals = sub_a["log10_density"].to_numpy()
        n_vals = sub_n["log10_density"].to_numpy()
        if weight_mode == "burned_area":
            ka = _gaussian_kde_1d(a_vals, grid, weights=sub_a["burn_area_km2"].to_numpy())
            kn = _gaussian_kde_1d(n_vals, grid, weights=sub_n["burn_area_km2"].to_numpy())
        elif weight_mode == "impacted_population":
            ka = _gaussian_kde_1d(
                a_vals, grid, weights=sub_a["impacted_population"].to_numpy() / total_cum_pop
            )
            kn = _gaussian_kde_1d(
                n_vals, grid, weights=sub_n["impacted_population"].to_numpy() / total_cum_pop
            )
        else:
            ka = _gaussian_kde_1d(a_vals, grid) * len(a_vals)
            kn = _gaussian_kde_1d(n_vals, grid) * len(n_vals)
        per_year_a[yr] = ka
        per_year_n[yr] = kn
        global_peak = max(global_peak, float(ka.max()), float(kn.max()))

    scale = 0.88 / global_peak
    base_a = per_year_a[first_yr] * scale
    base_n = per_year_n[first_yr] * scale

    max_env_a = np.max(np.vstack([per_year_a[y] * scale for y in years]), axis=0)
    max_env_n = np.max(np.vstack([per_year_n[y] * scale for y in years]), axis=0)

    regimes = [
        (r.name, max(r.log10_lo, x_lo), min(r.log10_hi, x_hi), r.color)
        for r in DENSITY_REGIMES
    ]

    regime_stats: list[dict] = []
    tot_exp_a = float(np.trapezoid(np.maximum(max_env_a - base_a, 0.0), grid))
    tot_exp_n = float(np.trapezoid(np.maximum(max_env_n - base_n, 0.0), grid))

    for name, r_lo, r_hi, r_col in regimes:
        mask = (grid >= r_lo) & (grid <= r_hi)
        g_sub = grid[mask]
        area_base_a = float(np.trapezoid(base_a[mask], g_sub))
        area_max_a = float(np.trapezoid(max_env_a[mask], g_sub))
        area_exp_a = float(np.trapezoid(np.maximum(max_env_a[mask] - base_a[mask], 0.0), g_sub))

        area_base_n = float(np.trapezoid(base_n[mask], g_sub))
        area_max_n = float(np.trapezoid(max_env_n[mask], g_sub))
        area_exp_n = float(np.trapezoid(np.maximum(max_env_n[mask] - base_n[mask], 0.0), g_sub))

        peak_yr_a = max(years, key=lambda y: float(np.trapezoid(per_year_a[y][mask], g_sub)))
        peak_yr_n = max(years, key=lambda y: float(np.trapezoid(per_year_n[y][mask], g_sub)))

        mult_a = (area_max_a / area_base_a) if area_base_a > 1e-4 else np.nan
        mult_n = (area_max_n / area_base_n) if area_base_n > 1e-4 else np.nan

        regime_stats.append(
            {
                "name": name,
                "lo": r_lo,
                "hi": r_hi,
                "color": r_col,
                "base_a": area_base_a,
                "max_a": area_max_a,
                "exp_a": area_exp_a,
                "share_exp_a": (area_exp_a / tot_exp_a * 100.0) if tot_exp_a > 0 else 0.0,
                "mult_a": mult_a,
                "peak_yr_a": peak_yr_a,
                "base_n": area_base_n,
                "max_n": area_max_n,
                "exp_n": area_exp_n,
                "share_exp_n": (area_exp_n / tot_exp_n * 100.0) if tot_exp_n > 0 else 0.0,
                "mult_n": mult_n,
                "peak_yr_n": peak_yr_n,
            }
        )

    fig = plt.figure(figsize=(14.5, 9.8), dpi=300, facecolor=LIGHT_BG)
    gs = gridspec.GridSpec(
        2, 1, height_ratios=[2.65, 1.10], hspace=0.28, left=0.06, right=0.97, top=0.81, bottom=0.07
    )
    ax = fig.add_subplot(gs[0])
    ax_bar = fig.add_subplot(gs[1])

    _style_light_axes(ax, grid_axis="x")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(-1.24, 1.32)
    xticks = np.arange(-3, 6, 1)
    ax.set_xticks(xticks)
    ax.set_xticklabels([format_density_tick(t) for t in xticks], fontsize=10.5, fontweight="bold", color=TEXT_COLOR)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.axhline(0.0, color=TEXT_COLOR, linewidth=1.1, alpha=0.65, zorder=2)

    for x0, width, hex_col, regime_lbl in DENSITY_BANDS:
        rect = patches.Rectangle(
            (x0, -1.24), width, 2.56, linewidth=0.0, facecolor=hex_col, alpha=0.07, zorder=0
        )
        ax.add_patch(rect)
        if x_lo < x0 < x_hi:
            ax.axvline(x0, color=hex_col, linestyle=":", linewidth=1.0, alpha=0.45, zorder=1)
        x_vis_lo = max(x0, x_lo)
        x_vis_hi = min(x0 + width, x_hi)
        if x_vis_hi > x_vis_lo:
            xc = (x_vis_lo + x_vis_hi) / 2.0
            ax.text(
                xc,
                1.26,
                regime_lbl,
                color=hex_col,
                fontsize=9.8,
                fontweight="bold",
                ha="center",
                va="top",
                path_effects=[pe.withStroke(linewidth=2.4, foreground=LIGHT_BG)],
                zorder=8,
            )

    ax.fill_between(
        grid, base_a, max_env_a, where=(max_env_a >= base_a),
        color=ANTHRO_COLOR, alpha=0.78, zorder=3,
        label=f"Anthropogenic Ignition Sources Envelope Expansion ({first_yr} → {first_yr}–{last_yr} Max)",
    )
    ax.plot(grid, max_env_a, color=TEXT_COLOR, linestyle="--", linewidth=1.25, alpha=0.85, zorder=5)

    ax.fill_between(
        grid, -base_n, -max_env_n, where=(max_env_n >= base_n),
        color=NATURAL_COLOR, alpha=0.78, zorder=3,
        label=f"Natural / Unknown Ignition Sources Envelope Expansion ({first_yr} → {first_yr}–{last_yr} Max)",
    )
    ax.plot(grid, -max_env_n, color=TEXT_COLOR, linestyle="--", linewidth=1.25, alpha=0.85, zorder=5)

    # Subtle unlabeled annual traces in source-matched hues to reveal individual-year trajectories
    for yr in years[1:]:
        yr_a = per_year_a[yr] * scale
        yr_n = per_year_n[yr] * scale
        ax.plot(grid, yr_a, color="#991b1b", linewidth=0.70, alpha=0.22, zorder=4)
        ax.plot(grid, -yr_n, color="#075985", linewidth=0.70, alpha=0.22, zorder=4)

    ax.fill_between(
        grid, 0.0, base_a, color="#e2e8f0", alpha=0.55, zorder=5,
        label=f"Baseline Year ({first_yr}) Distribution",
    )
    ax.plot(grid, base_a, color=TEXT_COLOR, linewidth=1.15, zorder=6)
    ax.fill_between(grid, 0.0, -base_n, color="#e2e8f0", alpha=0.55, zorder=5)
    ax.plot(grid, -base_n, color=TEXT_COLOR, linewidth=1.15, zorder=6)

    def _fmt_share(val: float, decimals: int = 1) -> str:
        if val <= 0:
            return "0%" if decimals == 0 else "0.0%"
        threshold = 1.0 if decimals == 0 else 10.0 ** (-decimals)
        if val < threshold:
            return f"<{threshold:g}%"
        return f"{val:.{decimals}f}%"

    for st in regime_stats:
        xc = (max(st["lo"], x_lo) + min(st["hi"], x_hi)) / 2.0
        mult_a_txt = f"{st['mult_a']:.1f}×" if not math.isnan(st["mult_a"]) else "New"
        mult_n_txt = f"{st['mult_n']:.1f}×" if not math.isnan(st["mult_n"]) else "New"
        ax.text(
            xc,
            1.11,
            f"Anthro: {mult_a_txt} ({_fmt_share(st['share_exp_a'], 0)})\nPeak: {st['peak_yr_a']}",
            color="#991b1b",
            fontsize=7.6,
            fontweight="bold",
            ha="center",
            va="top",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": CARD_BG, "edgecolor": st["color"], "alpha": 0.95, "linewidth": 1.0},
            zorder=9,
        )
        ax.text(
            xc,
            -1.17,
            f"Nat/Unk: {mult_n_txt} ({_fmt_share(st['share_exp_n'], 0)})\nPeak: {st['peak_yr_n']}",
            color="#075985",
            fontsize=7.6,
            fontweight="bold",
            ha="center",
            va="bottom",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": CARD_BG, "edgecolor": st["color"], "alpha": 0.95, "linewidth": 1.0},
            zorder=9,
        )

    ax.set_xlabel(
        "Area-Weighted Population Density in Burned Areas [persons / km²]",
        fontsize=11.5,
        fontweight="bold",
        color=TEXT_COLOR,
        labelpad=7,
    )
    if weight_mode == "burned_area":
        upper_ylabel = "Burned Area Density [km²]\n(▼ Natural/Unk  |  Anthropogenic ▲)"
    elif weight_mode == "impacted_population":
        upper_ylabel = "Impacted Population Density\n(▼ Natural/Unk  |  Anthropogenic ▲)"
    else:
        upper_ylabel = "Count-Scaled Fire Density\n(▼ Natural/Unk  |  Anthropogenic ▲)"
    ax.set_ylabel(upper_ylabel, fontsize=10, color=MUTED_TEXT, labelpad=10)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=2,
        frameon=True,
        facecolor=CARD_BG,
        edgecolor=GRID_COLOR,
        fontsize=8.8,
    )

    _style_light_axes(ax_bar, grid_axis="y")
    ax_bar.set_xlim(x_lo, x_hi)

    for x0, width, hex_col, _ in DENSITY_BANDS:
        rect = patches.Rectangle(
            (x0, 0.0), width, 100.0, linewidth=0.0, facecolor=hex_col, alpha=0.05, zorder=0
        )
        ax_bar.add_patch(rect)
        if x_lo < x0 < x_hi:
            ax_bar.axvline(x0, color=hex_col, linestyle=":", linewidth=1.0, alpha=0.45, zorder=1)

    x_centers = np.array([(max(st["lo"], x_lo) + min(st["hi"], x_hi)) / 2.0 for st in regime_stats])
    bar_w = 0.34

    exp_shares_a = [st["share_exp_a"] for st in regime_stats]
    exp_shares_n = [st["share_exp_n"] for st in regime_stats]

    b_a = ax_bar.bar(
        x_centers - bar_w / 2,
        exp_shares_a,
        width=bar_w,
        color=ANTHRO_COLOR,
        edgecolor=LIGHT_BG,
        linewidth=0.8,
        alpha=0.88,
        label=ANTHROPOGENIC_LABEL,
        zorder=3,
    )
    b_n = ax_bar.bar(
        x_centers + bar_w / 2,
        exp_shares_n,
        width=bar_w,
        color=NATURAL_COLOR,
        edgecolor=LIGHT_BG,
        linewidth=0.8,
        alpha=0.88,
        label=NATURAL_UNKNOWN_LABEL,
        zorder=3,
    )

    max_share = max(exp_shares_a + exp_shares_n) if regime_stats else 50.0
    ax_bar.set_ylim(0, max_share * 1.28)
    ax_bar.set_xticks(x_centers)
    ax_bar.set_xticklabels(
        [
            f"{st['name']}\n({DENSITY_REGIMES[i].short_range})"
            for i, st in enumerate(regime_stats)
        ],
        fontsize=8.8,
        fontweight="bold",
    )
    for tick_lbl, st in zip(ax_bar.get_xticklabels(), regime_stats):
        tick_lbl.set_color(st["color"])

    for bars, col in [(b_a, "#991b1b"), (b_n, "#075985")]:
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + max_share * 0.025,
                _fmt_share(h, 1),
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
                color=col,
            )

    ax_bar.set_ylabel("Share of Total Envelope\nExpansion (% of Δ)", fontsize=10, color=MUTED_TEXT)
    if weight_mode == "burned_area":
        bar_metric = "Burned-Area"
        main_metric = "Burned Area"
    elif weight_mode == "impacted_population":
        bar_metric = "Impacted-Population"
        main_metric = "Impacted Population"
    else:
        bar_metric = "Fire-Count"
        main_metric = "Frequency"
    ax_bar.set_title(
        f"Regime Breakdown of Maximum {bar_metric} Envelope Growth ({first_yr} Baseline → {first_yr}–{last_yr} Cumulative High-Water Mark)",
        fontsize=11.5,
        fontweight="bold",
        color=TEXT_COLOR,
        pad=8,
    )
    ax_bar.legend(loc="upper right", frameon=True, facecolor=CARD_BG, edgecolor=GRID_COLOR, fontsize=9)

    fig.suptitle(
        f"Expansion of California Wildfire {main_metric} Envelope Across Density Regimes ({first_yr} vs. {first_yr}–{last_yr} Max)",
        fontsize=15.5,
        fontweight="bold",
        color=TEXT_COLOR,
        y=0.955,
    )
    fig.text(
        0.5,
        0.912,
        f"Comparing the {first_yr} Baseline (Inner Core) Against the {first_yr}–{last_yr} Cumulative Maximum Envelope (Dashed Perimeter) by Ignition Source",
        fontsize=10.2,
        color=MUTED_TEXT,
        ha="center",
        va="top",
    )
    return fig



def plot_wildfire_drilldown_by_cause(
    all_fires_annual: pd.DataFrame,
    fire2pop: pd.DataFrame,
) -> plt.Figure:
    """3-panel full-width progressive temporal drill-down figure by ignition cause group:
      A. Annual Burned Area Across All Wildfires (1878–2025)
      B. Annual Estimated Impacted Population by Ignition Cause (1990–2025)
      C. Annual Damaged & Destroyed Structures by Ignition Cause (2013–2025)
    with distinct shaded availability windows and translucent zoom ribbons.
    """
    apply_light_theme()

    # --- Panel A data: all dated FRAP wildfires ---
    a_df = all_fires_annual.dropna(subset=["year_"]).copy()
    a_df["year_"] = a_df["year_"].astype(int)
    a_min_yr, a_max_yr = int(a_df["year_"].min()), int(a_df["year_"].max())
    a_years = list(range(a_min_yr, a_max_yr + 1))
    a_area = (
        a_df.set_index("year_")["burn_area_km2"]
        .reindex(a_years, fill_value=0.0)
        .to_numpy(dtype=float)
    )

    # --- Panel B data: 1990–2025 estimated impacted population by cause_group ---
    f2p = fire2pop.dropna(subset=["year_"]).copy()
    f2p["year_"] = f2p["year_"].astype(int)
    f2p["cause_group"] = f2p["cause_group"].fillna(NATURAL_UNKNOWN_LABEL)
    b_min_yr, b_max_yr = int(f2p["year_"].min()), int(f2p["year_"].max())
    b_years = list(range(b_min_yr, b_max_yr + 1))

    stack_order = [
        (ANTHROPOGENIC_LABEL, ANTHRO_COLOR, "Anthropogenic Ignition Sources"),
        (NATURAL_UNKNOWN_LABEL, NATURAL_COLOR, "Natural or Unknown Ignition Sources"),
    ]

    pop_by_yr = (
        f2p.groupby(["year_", "cause_group"])["impacted_population"]
        .sum()
        .unstack(fill_value=0.0)
        .reindex(index=b_years, fill_value=0.0)
    )

    # --- Panel C data: 2013–2025 damaged + destroyed structures by cause_group ---
    c_min_yr, c_max_yr = 2013, b_max_yr
    c_years = list(range(c_min_yr, c_max_yr + 1))
    dins_df = f2p[f2p["year_"] >= c_min_yr].copy()
    dins_df["dmg_dest"] = (
        dins_df["structures_destroyed"].fillna(0.0) + dins_df["structures_damaged"].fillna(0.0)
    )
    struct_by_yr = (
        dins_df.groupby(["year_", "cause_group"])["dmg_dest"]
        .sum()
        .unstack(fill_value=0.0)
        .reindex(index=c_years, fill_value=0.0)
    )

    for tbl in (pop_by_yr, struct_by_yr):
        for c_key, _, _ in stack_order:
            if c_key not in tbl.columns:
                tbl[c_key] = 0.0

    # --- Figure layout ---
    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(14.6, 12.6),
        dpi=300,
        facecolor=LIGHT_BG,
        gridspec_kw={"hspace": 0.44},
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.885, bottom=0.055)
    ax_a, ax_b, ax_c = axes

    # Distinct accent hues for each temporal drill-down window (distinct from Red & Blue bars)
    census_win_fill = "#d97706"   # Warm Amber for Census Window (1990-2025)
    census_win_edge = "#b45309"
    dins_win_fill = "#7c3aed"     # Royal Violet for CAL FIRE DINS Window (2013-2025)
    dins_win_edge = "#6d28d9"

    b_left, b_right = b_min_yr - 0.5, b_max_yr + 0.5
    c_left, c_right = c_min_yr - 0.5, c_max_yr + 0.5

    # ==================== PANEL A: 1878–2025 ====================
    _style_light_axes(ax_a, grid_axis="y")
    ax_a.axvspan(b_left, b_right, color=census_win_fill, alpha=0.10, zorder=1)

    ax_a.bar(
        a_years,
        a_area,
        width=0.82,
        color="#64748b",
        alpha=0.84,
        edgecolor=LIGHT_BG,
        linewidth=0.35,
        label="All Wildfires (Historical FRAP)",
        zorder=3,
    )
    roll5_a = pd.Series(a_area).rolling(window=5, min_periods=1, center=True).mean().to_numpy()
    ax_a.plot(
        a_years,
        roll5_a,
        color=ACCENT_PRIMARY,
        linewidth=2.2,
        zorder=7,
        label="5-Yr Rolling Average",
        path_effects=[pe.withStroke(linewidth=4.0, foreground=LIGHT_BG)],
    )
    ax_a.set_xlim(a_min_yr - 1.5, a_max_yr + 1.5)
    ax_a.set_ylim(0, a_area.max() * 1.18)
    ax_a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(round(v)):,}"))
    ax_a.set_ylabel("Burned Area [km²]", fontsize=10.6, fontweight="bold", color=TEXT_COLOR, labelpad=8)

    a_ticks = [1880, 1890, 1900, 1910, 1920, 1930, 1940, 1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020, a_max_yr]
    ax_a.set_xticks(a_ticks)
    ax_a.set_xticklabels([str(y) for y in a_ticks], fontsize=9.2, fontweight="bold")
    ax_a.text(
        0.012,
        0.93,
        f"A. Annual Burned Area Across All Wildfires ({a_min_yr}–{a_max_yr})",
        transform=ax_a.transAxes,
        va="top",
        ha="left",
        fontsize=12.0,
        fontweight="bold",
        color=TEXT_COLOR,
        bbox={"facecolor": LIGHT_BG, "edgecolor": "none", "alpha": 0.85, "pad": 2.0},
        zorder=9,
    )
    ax_a.text(
        (b_left + b_right) / 2.0,
        a_area.max() * 1.12,
        f"Census Window ({b_min_yr}–{b_max_yr})",
        ha="center",
        va="top",
        fontsize=8.8,
        fontweight="bold",
        color=census_win_edge,
        bbox={"facecolor": LIGHT_BG, "edgecolor": census_win_edge, "boxstyle": "round,pad=0.25", "linewidth": 0.9, "alpha": 0.94},
        zorder=9,
    )

    # ==================== PANEL B: 1990–2025 ====================
    _style_light_axes(ax_b, grid_axis="y")
    ax_b.axvspan(c_left, c_right, color=dins_win_fill, alpha=0.09, zorder=1)

    x_b = np.array(b_years)
    bottom_b = np.zeros(len(b_years), dtype=float)
    for c_key, c_col, c_lbl in stack_order:
        vals = pop_by_yr[c_key].to_numpy(dtype=float)
        ax_b.bar(
            x_b,
            vals,
            bottom=bottom_b,
            width=0.78,
            color=c_col,
            alpha=0.84,
            edgecolor=LIGHT_BG,
            linewidth=0.6,
            label=c_lbl,
            zorder=3,
        )
        bottom_b += vals

    roll5_b = pd.Series(bottom_b).rolling(window=5, min_periods=1, center=True).mean().to_numpy()
    ax_b.plot(
        x_b,
        roll5_b,
        color=ACCENT_PRIMARY,
        linewidth=2.4,
        zorder=7,
        path_effects=[pe.withStroke(linewidth=4.2, foreground=LIGHT_BG)],
    )
    ax_b.set_xlim(b_left, b_right)
    ax_b.set_ylim(0, bottom_b.max() * 1.22)
    ax_b.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(round(v)):,}"))
    ax_b.set_ylabel("Impacted Population\n[Persons]", fontsize=10.4, fontweight="bold", color=TEXT_COLOR, labelpad=8)
    ax_b.set_xticks(b_years)
    ax_b.set_xticklabels(
        [str(y) if (y % 2 == 0 or y == b_max_yr) else "" for y in b_years],
        fontsize=9.2,
        fontweight="bold",
    )
    ax_b.text(
        0.012,
        0.93,
        f"B. Annual Estimated Impacted Population by Ignition Cause ({b_min_yr}–{b_max_yr})",
        transform=ax_b.transAxes,
        va="top",
        ha="left",
        fontsize=12.0,
        fontweight="bold",
        color=TEXT_COLOR,
        bbox={"facecolor": LIGHT_BG, "edgecolor": "none", "alpha": 0.85, "pad": 2.0},
        zorder=9,
    )
    ax_b.text(
        (c_left + c_right) / 2.0,
        bottom_b.max() * 1.15,
        f"CAL FIRE DINS Window ({c_min_yr}–{c_max_yr})",
        ha="center",
        va="top",
        fontsize=8.8,
        fontweight="bold",
        color=dins_win_edge,
        bbox={"facecolor": LIGHT_BG, "edgecolor": dins_win_edge, "boxstyle": "round,pad=0.25", "linewidth": 0.9, "alpha": 0.94},
        zorder=9,
    )

    # ==================== PANEL C: 2013–2025 ====================
    _style_light_axes(ax_c, grid_axis="y")
    x_c = np.array(c_years)
    bottom_c = np.zeros(len(c_years), dtype=float)
    for c_key, c_col, _ in stack_order:
        vals = struct_by_yr[c_key].to_numpy(dtype=float)
        ax_c.bar(
            x_c,
            vals,
            bottom=bottom_c,
            width=0.68,
            color=c_col,
            alpha=0.84,
            edgecolor=LIGHT_BG,
            linewidth=0.7,
            zorder=3,
        )
        bottom_c += vals

    roll5_c = pd.Series(bottom_c).rolling(window=5, min_periods=1, center=True).mean().to_numpy()
    ax_c.plot(
        x_c,
        roll5_c,
        color=ACCENT_PRIMARY,
        linewidth=2.4,
        zorder=7,
        path_effects=[pe.withStroke(linewidth=4.2, foreground=LIGHT_BG)],
    )
    ax_c.set_xlim(c_left, c_right)
    ax_c.set_ylim(0, bottom_c.max() * 1.18)
    ax_c.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(round(v)):,}"))
    ax_c.set_ylabel("Damaged & Destroyed\nStructures [Count]", fontsize=10.4, fontweight="bold", color=TEXT_COLOR, labelpad=8)
    ax_c.set_xticks(c_years)
    ax_c.set_xticklabels([str(y) for y in c_years], fontsize=9.6, fontweight="bold")
    ax_c.set_xlabel("Fire Year", fontsize=11.6, fontweight="bold", color=TEXT_COLOR, labelpad=8)
    ax_c.text(
        0.012,
        0.93,
        f"C. Annual Damaged & Destroyed Structures by Ignition Cause ({c_min_yr}–{c_max_yr})",
        transform=ax_c.transAxes,
        va="top",
        ha="left",
        fontsize=12.0,
        fontweight="bold",
        color=TEXT_COLOR,
        bbox={"facecolor": LIGHT_BG, "edgecolor": "none", "alpha": 0.85, "pad": 2.0},
        zorder=9,
    )

    for ax_top in (ax_a, ax_b):
        for lbl in ax_top.get_xticklabels():
            lbl.set_path_effects([pe.withStroke(linewidth=3.2, foreground=LIGHT_BG)])
            lbl.set_zorder(10)

    # ==================== TRANSLUCENT ZOOM RIBBONS ====================
    fig.canvas.draw()

    def _add_zoom_ribbon(
        ax_upper: plt.Axes,
        ax_lower: plt.Axes,
        x_upper_left: float,
        x_upper_right: float,
        fill_color: str,
    ) -> None:
        inv_fig = fig.transFigure.inverted()
        ul_fig = inv_fig.transform(ax_upper.transData.transform((x_upper_left, 0.0)))
        ur_fig = inv_fig.transform(ax_upper.transData.transform((x_upper_right, 0.0)))
        ll_fig = inv_fig.transform(ax_lower.transAxes.transform((0.0, 1.0)))
        lr_fig = inv_fig.transform(ax_lower.transAxes.transform((1.0, 1.0)))

        poly = patches.Polygon(
            [ll_fig, lr_fig, ur_fig, ul_fig],
            closed=True,
            transform=fig.transFigure,
            facecolor=fill_color,
            edgecolor="none",
            alpha=0.10,
            zorder=0.5,
        )
        fig.add_artist(poly)

    _add_zoom_ribbon(ax_a, ax_b, b_left, b_right, census_win_fill)
    _add_zoom_ribbon(ax_b, ax_c, c_left, c_right, dins_win_fill)

    # ==================== TITLE & UNIFIED LEGEND ====================
    fig.suptitle(
        "Progressive Temporal Drill-Down: California Wildfire Burned Area, Population Exposure & Structural Losses by Ignition Cause",
        fontsize=13.6,
        fontweight="bold",
        color=TEXT_COLOR,
        y=0.968,
    )

    h_a, l_a = ax_a.get_legend_handles_labels()
    h_b, l_b = ax_b.get_legend_handles_labels()
    handles = [h_a[0], h_a[1]] + h_b
    labels = [l_a[0], l_a[1]] + l_b
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.535, 0.938),
        ncol=4,
        frameon=True,
        facecolor=CARD_BG,
        edgecolor=GRID_COLOR,
        fontsize=9.1,
        columnspacing=1.3,
        handletextpad=0.6,
    )

    return fig




def _save_fig(fig: plt.Figure, stem: str, output_dir: Path = DEFAULT_FIGURES_DIR) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor=LIGHT_BG)
    plt.close(fig)
    return png_path


def render_core_report_figures(
    data_dir: Path = DATA_DIR,
    output_dir: Path = DEFAULT_FIGURES_DIR,
    only: set[int] | None = None,
) -> dict[str, str]:
    """Render Figures 3, 6, 7, and 8 from the bundled Parquet snapshot."""
    apply_light_theme()
    fire2pop = load_fire2pop(data_dir)
    all_fires_annual = load_all_fires_annual(data_dir)

    specs: list[tuple[int, str, callable]] = [
        (3, "fig03_wildfire_burned_area_and_structures_drilldown_by_cause", lambda: plot_wildfire_drilldown_by_cause(all_fires_annual, fire2pop)),
        (6, "fig06_wildfire_event_exposure_pareto_front", lambda: plot_wildfire_event_exposure_pareto(fire2pop)),
        (7, "fig07_wildfire_frequency_envelope_expansion", lambda: plot_envelope_expansion_by_regime(fire2pop, weight_mode="count")),
        (8, "fig08_wildfire_impacted_population_envelope_expansion", lambda: plot_envelope_expansion_by_regime(fire2pop, weight_mode="impacted_population")),
    ]
    outputs: dict[str, str] = {}
    for fig_num, stem, builder in specs:
        if only is not None and fig_num not in only:
            continue
        fig = builder()
        png_p = _save_fig(fig, stem, output_dir=output_dir)
        outputs[f"fig{fig_num:02d}"] = str(png_p)
        logger.info("Saved Figure %d -> %s", fig_num, png_p)
    return outputs
