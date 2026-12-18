"""Multivariate wildfire anomaly scoring: Robust Mahalanobis Distance & Out-of-Sample Historical 2D KDE Novelty."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.patheffects as pe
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
from california_breakthrough_fires_blog.plotting.figures import (
    ACCENT_BLUE,
    ACCENT_CRIMSON,
    ACCENT_ORANGE,
    ANTHRO_COLOR,
    BORDER_COLOR,
    CARD_BG,
    DENSITY_BANDS,
    GRID_COLOR,
    LIGHT_BG,
    MUTED_TEXT,
    NATURAL_COLOR,
    TEXT_COLOR,
    _style_light_axes,
    apply_light_theme,
    format_density_tick,
)

matplotlib.use("Agg")

logger = logging.getLogger(__name__)

ANOMALIES_TABLE = "fire_anomalies"


def _robust_location_covariance(
    points: np.ndarray,
    trim_fraction: float = 0.80,
    n_iter: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate robust bivariate mean and covariance via iterative concentration (MCD-style)."""
    n = len(points)
    h = max(3, int(math.ceil(n * trim_fraction)))
    # Initialize with coordinate-wise median and MAD-scaled diagonal covariance
    mu = np.median(points, axis=0)
    mad = np.median(np.abs(points - mu), axis=0) * 1.4826
    cov = np.diag(np.maximum(mad, 1e-3) ** 2)

    for _ in range(n_iter):
        inv_cov = np.linalg.inv(cov)
        diff = points - mu
        d2 = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
        keep = np.argpartition(d2, h - 1)[:h]
        sub = points[keep]
        new_mu = sub.mean(axis=0)
        new_cov = np.cov(sub, rowvar=False)
        if np.allclose(new_mu, mu, atol=1e-6) and np.allclose(new_cov, cov, atol=1e-6):
            mu, cov = new_mu, new_cov
            break
        mu, cov = new_mu, new_cov

    # Consistency scaling factor for 2D Gaussian trimmed to `trim_fraction`
    # For chi2_2, P(D^2 <= c) = trim_fraction => c = -2 * ln(1 - trim_fraction)
    # Expected D^2 | D^2 <= c is 2 - c * (1 - trim_fraction) / trim_fraction (Wait: exact formula below)
    c_cut = -2.0 * math.log(1.0 - trim_fraction)
    # For Exp(1/2): E[X | X <= c] = 2 - c * exp(-c/2) / (1 - exp(-c/2))
    # Since cov_sub = E[(x-mu)(x-mu)^T | D^2 <= c] = (E[D^2 | D^2 <= c] / 2) * Sigma
    expected_d2_trunc = 2.0 - c_cut * (1.0 - trim_fraction) / trim_fraction
    consistency_scale = 2.0 / max(expected_d2_trunc, 1e-3)
    return mu, cov * consistency_scale


def _eval_2d_kde_at_points(
    train_xy: np.ndarray,
    query_xy: np.ndarray,
    bw_adjust: float = 0.90,
) -> np.ndarray:
    """Evaluate a 2D Gaussian KDE fitted on `train_xy` at `query_xy` using Scott's rule."""
    n = len(train_xy)
    if n < 2 or len(query_xy) == 0:
        return np.zeros(len(query_xy), dtype=float)
    factor = (n ** (-1.0 / 6.0)) * bw_adjust
    bx = max(0.22, float(np.std(train_xy[:, 0], ddof=1)) * factor)
    by = max(0.22, float(np.std(train_xy[:, 1], ddof=1)) * factor)

    # Chunked evaluation to keep memory small even for 8,000+ points
    out = np.empty(len(query_xy), dtype=float)
    norm_const = 1.0 / (2.0 * math.pi * bx * by * n)
    chunk = 512
    for start in range(0, len(query_xy), chunk):
        q = query_xy[start : start + chunk]
        dx = (q[:, 0:1] - train_xy[None, :, 0]) / bx
        dy = (q[:, 1:2] - train_xy[None, :, 1]) / by
        out[start : start + chunk] = np.exp(-0.5 * (dx * dx + dy * dy)).sum(axis=1) * norm_const
    return out


def _weighted_covariance(cov: np.ndarray, density_weight: float) -> tuple[np.ndarray, float, float]:
    """Build the effective weighted covariance Σ_W = S W^{-1} R W^{-1} S for density share α ∈ (0, 1).

    Uses trace-preserving weights w_rho = sqrt(2*α), w_area = sqrt(2*(1-α)) so that
    w_rho^2 + w_area^2 = 2 and α = 0.50 recovers the exact unweighted covariance.
    """
    if not (0.0 < density_weight < 1.0):
        raise ValueError(f"density_weight must be strictly between 0 and 1, got {density_weight}")
    w_rho = math.sqrt(2.0 * density_weight)
    w_area = math.sqrt(2.0 * (1.0 - density_weight))
    sd = np.sqrt(np.diag(cov))
    corr_mat = cov / np.outer(sd, sd)
    w_inv = np.diag([1.0 / w_rho, 1.0 / w_area])
    s_mat = np.diag(sd)
    cov_w = s_mat @ w_inv @ corr_mat @ w_inv @ s_mat
    return cov_w, w_rho, w_area


def compute_fire_anomalies(
    data_dir: Path = DATA_DIR,
    tables_dir: Path = DEFAULT_TABLES_DIR,
    burn_in_years: int = 5,
    density_weight: float = 0.67,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute Robust Mahalanobis Distance, Density-Weighted Mahalanobis, and Historical 2D KDE Novelty."""
    df = load_fire2pop(data_dir)
    df = (
        df[(df["burn_area_km2"] > 0) & (df["area_weighted_pop_density_km2"] > 0)][
            [
                "fire_id",
                "year_",
                "fire_name",
                "cause",
                "cause_desc",
                "cause_group",
                "burn_area_km2",
                "impacted_population",
                "area_weighted_pop_density_km2",
            ]
        ]
        .sort_values(["year_", "fire_id"])
        .reset_index(drop=True)
    )
    df["year_"] = df["year_"].astype(int)
    df["log_density"] = np.log10(df["area_weighted_pop_density_km2"])
    df["log_area"] = np.log10(df["burn_area_km2"])

    pts = df[["log_density", "log_area"]].to_numpy(dtype=float)

    # ---- Option #2: Robust Mahalanobis Distance (unweighted baseline + optional density-weighted) ----
    mu, cov = _robust_location_covariance(pts, trim_fraction=0.80)
    inv_cov = np.linalg.inv(cov)
    diff = pts - mu
    d2 = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
    dm = np.sqrt(np.maximum(d2, 0.0))

    cov_w, w_rho, w_area = _weighted_covariance(cov, density_weight)
    inv_cov_w = np.linalg.inv(cov_w)
    d2_w = np.einsum("ij,jk,ik->i", diff, inv_cov_w, diff)
    dm_w = np.sqrt(np.maximum(d2_w, 0.0))

    df["mahalanobis_d"] = dm
    # Exact chi^2 with df=2 upper-tail p-value: P(chi2_2 >= d^2) = exp(-d^2 / 2)
    df["mahalanobis_pvalue"] = np.exp(-0.5 * d2)
    df["mahalanobis_surprisal"] = -np.log10(np.maximum(df["mahalanobis_pvalue"], 1e-300))

    # Flag upper-right compound extremes (above robust centroid in BOTH density and burned area)
    df["is_upper_right_compound"] = (df["log_density"] > mu[0]) & (df["log_area"] > mu[1])
    # Directional compound Mahalanobis: positive for upper-right compound quadrant, NaN otherwise
    df["compound_mahalanobis_d"] = np.where(df["is_upper_right_compound"], dm, np.nan)
    df["density_weight"] = float(density_weight)
    df["weighted_mahalanobis_d"] = dm_w
    df["compound_weighted_mahalanobis_d"] = np.where(df["is_upper_right_compound"], dm_w, np.nan)

    # ---- Option #4: Out-of-Sample Historical 2D KDE Novelty ----
    years = sorted(df["year_"].unique())
    min_eval_year = years[0] + burn_in_years
    hist_density = np.full(len(df), np.nan, dtype=float)
    hist_surprisal = np.full(len(df), np.nan, dtype=float)
    hist_hdr_pct = np.full(len(df), np.nan, dtype=float)

    for yr in years:
        if yr < min_eval_year:
            continue
        prior_mask = (df["year_"] < yr).to_numpy()
        cur_mask = (df["year_"] == yr).to_numpy()
        train_xy = pts[prior_mask]
        query_xy = pts[cur_mask]

        # Evaluate KDE on current year's fires AND on prior fires (to compute HDR percentile)
        q_dens = _eval_2d_kde_at_points(train_xy, query_xy)
        t_dens = _eval_2d_kde_at_points(train_xy, train_xy)

        hist_density[cur_mask] = q_dens
        hist_surprisal[cur_mask] = -np.log10(np.maximum(q_dens, 1e-12))
        # HDR percentile: % of prior fires with HIGHER density than query fire (99.9% = extreme outlier)
        t_sorted = np.sort(t_dens)
        # Number of prior fires with density <= q_d
        rank_le = np.searchsorted(t_sorted, q_dens, side="right")
        hdr_pct = (1.0 - rank_le / len(t_sorted)) * 100.0
        hist_hdr_pct[cur_mask] = np.clip(hdr_pct, 0.0, 100.0)

    df["historical_kde_density"] = hist_density
    df["historical_kde_surprisal"] = hist_surprisal
    df["historical_hdr_percentile"] = hist_hdr_pct
    df["compound_kde_surprisal"] = np.where(df["is_upper_right_compound"], hist_surprisal, np.nan)

    # Persist to PostGIS and CSV
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    csv_path = tables_dir / "fire_anomalies.csv"
    df.to_csv(csv_path, index=False)

    corr = float(cov[0, 1] / math.sqrt(cov[0, 0] * cov[1, 1]))
    meta = {
        "n_fires": len(df),
        "robust_mu_log_density": float(mu[0]),
        "robust_mu_log_area": float(mu[1]),
        "robust_cov": cov.tolist(),
        "weighted_cov": cov_w.tolist(),
        "density_weight": float(density_weight),
        "w_rho": float(w_rho),
        "w_area": float(w_area),
        "w_ratio": float(w_rho / w_area),
        "robust_corr": corr,
        "min_historical_eval_year": int(min_eval_year),
        "csv_path": str(csv_path),
    }
    return df, meta


def _draw_mahalanobis_ellipse(
    ax: plt.Axes,
    mu: np.ndarray,
    cov: np.ndarray,
    n_sigma: float,
    color: str = "#475569",
    linestyle: str = "--",
    linewidth: float = 1.0,
    label_text: str | None = None,
) -> None:
    """Draw a constant-Mahalanobis-distance ellipse (D_M = n_sigma) on `ax`."""
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    angle_deg = math.degrees(math.atan2(eigvecs[1, 0], eigvecs[0, 0]))
    width = 2.0 * n_sigma * math.sqrt(max(eigvals[0], 0.0))
    height = 2.0 * n_sigma * math.sqrt(max(eigvals[1], 0.0))
    ell = patches.Ellipse(
        xy=(mu[0], mu[1]),
        width=width,
        height=height,
        angle=angle_deg,
        facecolor="none",
        edgecolor=color,
        linestyle=linestyle,
        linewidth=linewidth,
        alpha=0.95,
        zorder=8,
        path_effects=[pe.withStroke(linewidth=linewidth + 1.8, foreground=LIGHT_BG, alpha=0.88)],
    )
    ax.add_patch(ell)
    if label_text:
        # Pick a clean point on the ellipse inside the visible axis bounds
        x_lo, x_hi = ax.get_xlim()
        y_lo, y_hi = ax.get_ylim()
        # Sample angles around the ellipse and prefer bottom-center for inner contours (<=3σ)
        # and upper-left whitespace for outer contours (>=4σ)
        angles = np.linspace(0, 2 * math.pi, 360, endpoint=False)
        pts_ell = np.array([
            mu + n_sigma * (eigvecs @ np.array([math.sqrt(eigvals[0]) * math.cos(a), math.sqrt(eigvals[1]) * math.sin(a)]))
            for a in angles
        ])
        in_bounds = (
            (pts_ell[:, 0] > x_lo + 0.35)
            & (pts_ell[:, 0] < x_hi - 0.35)
            & (pts_ell[:, 1] > y_lo + 0.30)
            & (pts_ell[:, 1] < y_hi - 0.55)
        )
        valid_pts = pts_ell[in_bounds]
        if len(valid_pts) > 0:
            # Align all sigma labels along a clean upper-left-to-center diagonal ray (~130 deg)
            target_ang = math.radians(130.0)
            pt_angs = np.arctan2(valid_pts[:, 1] - mu[1], valid_pts[:, 0] - mu[0])
            ang_diff = np.abs(np.arctan2(np.sin(pt_angs - target_ang), np.cos(pt_angs - target_ang)))
            lx, ly = valid_pts[int(np.argmin(ang_diff))]
            ax.text(
                lx,
                ly,
                label_text,
                fontsize=8.2,
                fontweight="bold",
                color=color,
                ha="center",
                va="center",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": LIGHT_BG, "edgecolor": color, "linewidth": 0.6, "alpha": 0.94},
                zorder=9,
            )


def plot_mahalanobis_anomaly_diagnostics(
    df: pd.DataFrame,
    mu: np.ndarray,
    cov: np.ndarray,
    density_weight: float = 0.67,
    callout_threshold: float | None = None,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    fig_stem: str | None = None,
) -> Path:
    """Diagnostic Figure for Robust or Density-Weighted Mahalanobis Ellipses + Annual Compound Swarm."""
    apply_light_theme()
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    is_weighted = abs(density_weight - 0.50) > 1e-6
    cov_plot, w_rho, w_area = _weighted_covariance(cov, density_weight)
    dist_col = "weighted_mahalanobis_d" if (is_weighted and "weighted_mahalanobis_d" in df.columns) else "mahalanobis_d"

    fig = plt.figure(figsize=(16.5, 8.5), dpi=300, facecolor=LIGHT_BG)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.35, 1.0], wspace=0.28, left=0.06, right=0.97, top=0.845, bottom=0.10)
    ax_sc = fig.add_subplot(gs[0])
    ax_rk = fig.add_subplot(gs[1])

    # ---- Left Panel: Joint Space with Robust/Weighted Mahalanobis Covariance Ellipses ----
    _style_light_axes(ax_sc, grid_axis="both")
    x_lo, x_hi = -3.0, 5.0
    y_lo, y_hi = -4.5, 4.4
    ax_sc.set_xlim(x_lo, x_hi)
    ax_sc.set_ylim(y_lo, y_hi)

    for x0, width, hex_col, regime_lbl in DENSITY_BANDS:
        rect = patches.Rectangle(
            (x0, y_lo), width, y_hi - y_lo, linewidth=0.0, facecolor=hex_col, alpha=0.06, zorder=0
        )
        ax_sc.add_patch(rect)
        x_vis_lo = max(x0, x_lo)
        x_vis_hi = min(x0 + width, x_hi)
        if x_vis_hi > x_vis_lo:
            xc = (x_vis_lo + x_vis_hi) / 2.0
            ax_sc.text(
                xc,
                y_hi - 0.14,
                regime_lbl,
                color=hex_col,
                fontsize=7.8,
                fontweight="bold",
                ha="center",
                va="top",
                path_effects=[pe.withStroke(linewidth=3.2, foreground=LIGHT_BG)],
                zorder=10,
            )

    # Highlight upper-right compound quadrant boundary lines through robust centroid
    ax_sc.axvline(mu[0], color=BORDER_COLOR, linestyle=":", linewidth=0.9, alpha=0.65, zorder=2)
    ax_sc.axhline(mu[1], color=BORDER_COLOR, linestyle=":", linewidth=0.9, alpha=0.65, zorder=2)
    quad_tint = "#475569"
    quad_edge = "#1e293b"
    quad_rect = patches.Rectangle(
        (mu[0], mu[1]),
        x_hi - mu[0],
        y_hi - mu[1],
        linewidth=0.0,
        facecolor=quad_tint,
        alpha=0.09,
        zorder=1,
    )
    ax_sc.add_patch(quad_rect)
    # Crisp dashed border along the two interior edges of the upper-right quadrant (above scatter cloud)
    quad_pe = [pe.withStroke(linewidth=3.6, foreground=LIGHT_BG, alpha=0.92)]
    ax_sc.plot(
        [mu[0], mu[0]], [mu[1], y_hi],
        color=quad_edge, linestyle="--", linewidth=2.0, alpha=0.92, zorder=8.5, path_effects=quad_pe,
    )
    ax_sc.plot(
        [mu[0], x_hi], [mu[1], mu[1]],
        color=quad_edge, linestyle="--", linewidth=2.0, alpha=0.92, zorder=8.5, path_effects=quad_pe,
    )
    n_comp = int(df["is_upper_right_compound"].sum())
    ax_sc.text(
        x_hi - 0.12,
        mu[1] + 0.14,
        f"Upper-Right Quadrant (N = {n_comp:,})",
        fontsize=8.0,
        fontweight="bold",
        color=quad_edge,
        ha="right",
        va="bottom",
        alpha=0.96,
        path_effects=[pe.withStroke(linewidth=3.0, foreground=LIGHT_BG, alpha=0.95)],
        zorder=9.5,
    )

    first_yr, last_yr = int(df["year_"].min()), int(df["year_"].max())

    # Color-code left panel by Fire Year, de-emphasizing fires outside the Upper-Right Quadrant
    df_sorted = df.sort_values("year_")
    df_out = df_sorted[~df_sorted["is_upper_right_compound"]]
    df_in = df_sorted[df_sorted["is_upper_right_compound"]]

    ax_sc.scatter(
        df_out["log_density"],
        df_out["log_area"],
        c=df_out["year_"],
        cmap="plasma_r",
        vmin=first_yr,
        vmax=last_yr,
        s=12,
        alpha=0.22,
        edgecolors="none",
        zorder=3,
    )
    sc = ax_sc.scatter(
        df_in["log_density"],
        df_in["log_area"],
        c=df_in["year_"],
        cmap="plasma_r",
        vmin=first_yr,
        vmax=last_yr,
        s=16,
        alpha=0.82,
        edgecolors="none",
        zorder=3.5,
    )

    for n_sig, ls in [(1, ":"), (2, "--"), (3, "--"), (4, "-."), (5, "-")]:
        _draw_mahalanobis_ellipse(
            ax_sc, mu, cov_plot, n_sigma=n_sig, color=TEXT_COLOR, linestyle=ls, linewidth=1.75, label_text=f"{n_sig}σ"
        )

    # Annotate top 8 upper-right compound anomalies (or above explicit threshold) for full feature parity
    compound = df[df["is_upper_right_compound"]].sort_values(dist_col, ascending=False)
    if callout_threshold is not None:
        to_callout = compound[compound[dist_col] >= callout_threshold].copy()
    else:
        to_callout = compound.head(8).copy()

    # Radial arc-aligned non-overlapping coordinates (tx, ty, ha) fanning outward around the upper-right ellipse
    if is_weighted:
        label_targets: dict[tuple[str, int], tuple[str, float, float, str]] = {
            ("THOMAS", 2017): ("Thomas (2017)", 1.05, 3.82, "center"),
            ("CEDAR", 2003): ("Cedar (2003)", 2.12, 3.80, "left"),
            ("WITCH", 2007): ("Witch (2007)", 2.58, 3.40, "left"),
            ("CAMP", 2018): ("Camp (2018)", 2.92, 2.98, "left"),
            ("WOOLSEY", 2018): ("Woolsey (2018)", 3.16, 2.54, "left"),
            ("GRAND PRIX", 2003): ("Grand Prix (2003)", 3.30, 2.08, "left"),
            ("WILLIAMS", 2002): ("Williams (2002)", 3.38, 1.62, "left"),
            ("EATON", 2025): ("Eaton (2025)", 3.42, 1.14, "left"),
            ("HEMLOCK - JULY", 1997): ("Hemlock - July (1997)", 3.32, 0.64, "left"),
            ("PALISADES", 2025): ("Palisades (2025)", 3.20, 0.16, "left"),
        }
    else:
        label_targets = {
            ("CARR", 2018): ("Carr (2018)", -0.35, 3.30, "right"),
            ("HENNESSEY", 2020): ("Hennessey (2020)", -0.05, 3.82, "right"),
            ("THOMAS", 2017): ("Thomas (2017)", 1.32, 3.92, "center"),
            ("CEDAR", 2003): ("Cedar (2003)", 2.38, 3.74, "left"),
            ("WITCH", 2007): ("Witch (2007)", 2.74, 3.30, "left"),
            ("CAMP", 2018): ("Camp (2018)", 2.98, 2.86, "left"),
            ("SIMI", 2003): ("Simi (2003)", 3.14, 2.40, "left"),
            ("WOOLSEY", 2018): ("Woolsey (2018)", 3.24, 1.94, "left"),
        }

    for _, r in to_callout.iterrows():
        fname = str(r["fire_name"] or "UNNAMED").upper().strip()
        fyr = int(r["year_"])
        px, py, d_val = float(r["log_density"]), float(r["log_area"]), float(r[dist_col])
        pt_col = matplotlib.colormaps["plasma_r"]((fyr - first_yr) / max(last_yr - first_yr, 1))
        ax_sc.scatter([px], [py], s=58, color=pt_col, edgecolor=TEXT_COLOR, linewidth=1.25, zorder=10)
        if (fname, fyr) in label_targets:
            disp_lbl, tx, ty, ha = label_targets[(fname, fyr)]
        else:
            disp_lbl = f"{fname.title()} ({fyr})"
            tx, ty, ha = px + 0.85, py + 0.25, "left"
        ax_sc.annotate(
            f"{disp_lbl}  [{d_val:.2f}σ]",
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=7.4,
            fontweight="bold",
            color=TEXT_COLOR,
            ha=ha,
            va="center",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": CARD_BG, "edgecolor": TEXT_COLOR, "alpha": 0.95, "linewidth": 0.85},
            arrowprops={"arrowstyle": "->", "color": TEXT_COLOR, "lw": 0.92, "alpha": 0.90},
            zorder=11,
        )

    ax_sc.set_xlim(x_lo, x_hi)
    ax_sc.set_ylim(y_lo, y_hi)
    xticks = np.arange(-3, 6, 1)
    yticks = np.arange(-4, 5, 1)
    ax_sc.set_xticks(xticks)
    ax_sc.set_xticklabels([format_density_tick(t) for t in xticks], fontsize=8.5, fontweight="bold")
    ax_sc.set_yticks(yticks)
    ax_sc.set_yticklabels([format_density_tick(t) for t in yticks], fontsize=8.5, fontweight="bold")
    ax_sc.set_xlabel("Area-Weighted Population Density [persons / km²]", fontsize=10.5, fontweight="bold", labelpad=7)
    ax_sc.set_ylabel("Total Wildfire Burned Area [km²]", fontsize=10.5, fontweight="bold", labelpad=7)
    left_title = (
        f"Joint Size–Density Space & Consequence-Weighted Contours (α = {density_weight:.2f})"
        if is_weighted
        else "Joint Size–Density Space & Robust Mahalanobis Contours"
    )
    ax_sc.set_title(left_title, fontsize=11.6 if is_weighted else 12.0, fontweight="bold", pad=10)

    cax = ax_sc.inset_axes([0.03, 0.055, 0.30, 0.025])
    cbar = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cbar.set_label("Fire Year", fontsize=8.0, fontweight="bold", color=TEXT_COLOR, labelpad=2.5)
    cbar.set_ticks([y for y in [1990, 1995, 2000, 2005, 2010, 2015, 2020, last_yr] if first_yr <= y <= last_yr])
    cbar.ax.tick_params(labelsize=7.2, colors=TEXT_COLOR)

    # ---- Right Panel: Annual Swarmplot of Upper-Right Compound Mahalanobis Distances ----
    _style_light_axes(ax_rk, grid_axis="x")
    years_all = sorted(compound["year_"].unique())
    yrs_arr = np.array(years_all, dtype=int)

    ax_rk.axvline(3.0, color=BORDER_COLOR, linestyle="--", linewidth=1.1, zorder=1)
    ax_rk.axvline(4.0, color=BORDER_COLOR, linestyle=":", linewidth=1.0, alpha=0.8, zorder=1)

    # Subtle horizontal row guides for each year
    for yr in years_all:
        ax_rk.axhline(yr, color=GRID_COLOR, linewidth=0.45, alpha=0.55, zorder=0)

    # Build clean beeswarm / quasirandom vertical offsets per year (no clipping/overflow)
    rng = np.random.default_rng(2025)
    swarm_x_ant: list[float] = []
    swarm_y_ant: list[float] = []
    swarm_x_nat: list[float] = []
    swarm_y_nat: list[float] = []

    idx_max = compound.groupby("year_")[dist_col].idxmax()
    ann_max = compound.loc[idx_max].sort_values("year_").reset_index(drop=True)
    max_fire_ids = set(ann_max["fire_id"].tolist())

    for yr in years_all:
        sub_y = compound[compound["year_"] == yr].sort_values(dist_col).reset_index(drop=True)
        vals = sub_y[dist_col].to_numpy()
        fids = sub_y["fire_id"].to_numpy()
        is_ant = (sub_y["cause_group"] == ANTHROPOGENIC_LABEL).to_numpy()
        if len(vals) == 0:
            continue
        if len(vals) >= 4 and np.std(vals) > 1e-6:
            bw = max(0.22 * float(np.std(vals)), 0.08)
            diffs = (vals[:, None] - vals[None, :]) / bw
            dens = np.exp(-0.5 * diffs * diffs).sum(axis=1)
            dens_norm = dens / max(float(dens.max()), 1e-9)
        else:
            dens_norm = np.zeros_like(vals)

        signs = np.where(np.arange(len(vals)) % 2 == 0, 1.0, -1.0)
        u_mag = rng.uniform(0.12, 1.0, size=len(vals))
        offsets = signs * u_mag * dens_norm * 0.34
        is_peak = np.isin(fids, list(max_fire_ids))
        offsets[is_peak] = 0.0

        ys = yr + offsets
        swarm_x_nat.extend(vals[~is_ant].tolist())
        swarm_y_nat.extend(ys[~is_ant].tolist())
        swarm_x_ant.extend(vals[is_ant].tolist())
        swarm_y_ant.extend(ys[is_ant].tolist())

    ax_rk.scatter(
        swarm_x_nat,
        swarm_y_nat,
        color=NATURAL_COLOR,
        s=15,
        alpha=0.72,
        edgecolors="#334155",
        linewidths=0.25,
        zorder=3,
        label="Natural / Unknown",
    )
    ax_rk.scatter(
        swarm_x_ant,
        swarm_y_ant,
        color=ANTHRO_COLOR,
        s=16,
        alpha=0.78,
        edgecolors="#334155",
        linewidths=0.25,
        zorder=3.5,
        label="Anthropogenic",
    )

    # Connect annual maximum compound anomalies with a crisp vertical profile line
    ax_rk.plot(
        ann_max[dist_col],
        ann_max["year_"],
        color=TEXT_COLOR,
        linewidth=1.55,
        alpha=0.82,
        zorder=5,
        path_effects=[pe.withStroke(linewidth=3.0, foreground=LIGHT_BG, alpha=0.85)],
    )

    # Highlight annual maximum extreme fires colored by their ignition source with bold dark ring
    peak_colors = [
        ANTHRO_COLOR if cg == ANTHROPOGENIC_LABEL else NATURAL_COLOR
        for cg in ann_max["cause_group"]
    ]
    ax_rk.scatter(
        ann_max[dist_col],
        ann_max["year_"],
        s=56,
        c=peak_colors,
        edgecolor=TEXT_COLOR,
        linewidth=1.25,
        zorder=6,
    )
    # Proxy legend entry for Annual Peak ring
    ax_rk.scatter(
        [],
        [],
        s=52,
        facecolor=CARD_BG,
        edgecolor=TEXT_COLOR,
        linewidth=1.3,
        label="Annual Peak",
    )

    # Label every year's peak compound fire with opacity proportional to the min-max range of annual maxima
    d_min_ann = float(ann_max[dist_col].min())
    d_max_ann = float(ann_max[dist_col].max())
    d_span_ann = max(d_max_ann - d_min_ann, 1e-9)

    for _, r in ann_max.iterrows():
        yr_i = int(r["year_"])
        d_i = float(r[dist_col])
        raw_name = str(r["fire_name"] or "UNNAMED").strip().title()
        disp_name = raw_name.replace(" Complex", "")
        rel = (d_i - d_min_ann) / d_span_ann
        lbl_alpha = 0.28 + 0.72 * rel
        is_major = rel >= 0.55
        ax_rk.text(
            d_i + 0.08,
            yr_i,
            f"{disp_name} ({d_i:.2f}σ)",
            va="center",
            ha="left",
            fontsize=7.7 if is_major else 7.2,
            fontweight="bold" if is_major else "normal",
            color=TEXT_COLOR,
            alpha=lbl_alpha,
            path_effects=[pe.withStroke(linewidth=2.4, foreground=LIGHT_BG, alpha=0.80)],
            zorder=7,
        )

    x_right_lim = max(4.65, d_max_ann + 1.15) if is_weighted else 5.25
    ax_rk.set_xlim(0.0, x_right_lim)
    ax_rk.set_ylim(int(yrs_arr.min()) - 0.8, int(yrs_arr.max()) + 2.3)
    ax_rk.set_yticks(yrs_arr)
    ax_rk.set_yticklabels([str(y) if (y % 2 == 0 or y == int(yrs_arr.max())) else "" for y in yrs_arr], fontsize=8.5, fontweight="bold")
    rk_xlabel = (
        f"Consequence-Weighted Anomaly Index  (α = {density_weight:.2f})"
        if is_weighted
        else "Compound Mahalanobis Distance [σ]"
    )
    ax_rk.set_xlabel(rk_xlabel, fontsize=10.5, fontweight="bold", labelpad=7)
    ax_rk.set_ylabel("Fire Year", fontsize=10.5, fontweight="bold", labelpad=6)
    ax_rk.yaxis.label.set_path_effects([pe.withStroke(linewidth=3.0, foreground=LIGHT_BG, alpha=0.90)])
    for lbl in ax_rk.get_yticklabels():
        lbl.set_path_effects([pe.withStroke(linewidth=2.8, foreground=LIGHT_BG, alpha=0.90)])
    ax_rk.set_title(
        f"Annual Distribution of Upper-Right Compound Anomalies ({first_yr}–{last_yr}, N = {n_comp:,})",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax_rk.legend(loc="upper center", ncol=3, frameon=True, facecolor=CARD_BG, edgecolor=GRID_COLOR, fontsize=7.8, columnspacing=0.9, handletextpad=0.35)

    # Translucent zoom ribbon linking the left panel's Upper-Right Quadrant to the right panel
    fig.canvas.draw()
    inv_fig = fig.transFigure.inverted()
    q_top_fig = inv_fig.transform(ax_sc.transData.transform((x_hi, y_hi)))
    q_bot_fig = inv_fig.transform(ax_sc.transData.transform((x_hi, mu[1])))
    r_top_fig = inv_fig.transform(ax_rk.transAxes.transform((0.0, 1.0)))
    r_bot_fig = inv_fig.transform(ax_rk.transAxes.transform((0.0, 0.0)))
    ribbon = patches.Polygon(
        [q_bot_fig, q_top_fig, r_top_fig, r_bot_fig],
        closed=True,
        transform=fig.transFigure,
        facecolor=quad_tint,
        edgecolor="none",
        alpha=0.09,
        zorder=0.5,
    )
    fig.add_artist(ribbon)

    corr_val = float(cov[0, 1] / math.sqrt(cov[0, 0] * cov[1, 1]))
    if is_weighted:
        w_ratio = w_rho / w_area
        fig.suptitle(
            f"Consequence-Weighted Wildfire Anomaly Index (α = {density_weight:.2f}, w_ρ/w_A = {w_ratio:.2f}×, {first_yr}–{last_yr})",
            fontsize=13.8,
            fontweight="bold",
            color=TEXT_COLOR,
            y=0.975,
        )
        fig.text(
            0.5,
            0.928,
            f"Density Weight w_ρ = {w_rho:.2f}, Area Weight w_A = {w_area:.2f} (w_ρ² + w_A² = 2)  |  Robust Size–Density Correlation ρ = {corr_val:+.2f}",
            fontsize=9.8,
            color=MUTED_TEXT,
            ha="center",
            va="top",
        )
        alpha_slug = f"alpha{int(round(density_weight * 100)):03d}"
        stem = fig_stem or f"fig09_wildfire_mahalanobis_weighted_{alpha_slug}_diagnostics"
        out_path = out_dir / f"{stem}.png"
    else:
        fig.suptitle(
            f"Covariance-Adjusted Wildfire Anomaly Scoring (Robust Mahalanobis Distance, {first_yr}–{last_yr})",
            fontsize=14.0,
            fontweight="bold",
            color=TEXT_COLOR,
            y=0.975,
        )
        fig.text(
            0.5,
            0.928,
            f"Robust Size–Density Correlation ρ = {corr_val:+.2f}  |  Upper-Right Compound Quadrant Flags Fires Simultaneously Large and High-Density",
            fontsize=9.8,
            color=MUTED_TEXT,
            ha="center",
            va="top",
        )
        stem = fig_stem or "wildfire_mahalanobis_anomaly_diagnostics"
        out_path = out_dir / f"{stem}.png"

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=LIGHT_BG)
    plt.close(fig)
    return out_path


def plot_historical_kde_novelty_diagnostics(
    df: pd.DataFrame,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
) -> Path:
    """Diagnostic Figure for Out-of-Sample Historical 2D KDE Novelty Timeline & Cross-Metric Comparison."""
    apply_light_theme()
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sub = df.dropna(subset=["historical_kde_surprisal"]).copy()
    compound = sub[sub["is_upper_right_compound"]].copy()

    fig = plt.figure(figsize=(15.5, 10.2), dpi=300, facecolor=LIGHT_BG)
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.15, 1.15], hspace=0.34, left=0.07, right=0.97, top=0.87, bottom=0.07)
    ax_tl = fig.add_subplot(gs[0])
    ax_cmp = fig.add_subplot(gs[1])

    # ---- Top Panel: Temporal Trajectory of Out-of-Sample Historical KDE Novelty (2005-2025) ----
    _style_light_axes(ax_tl, grid_axis="both")
    years = sorted(sub["year_"].unique())

    # Background scatter of non-compound fires (muted slate) and upper-right compound fires (colored by density)
    non_comp = sub[~sub["is_upper_right_compound"]]
    rng = np.random.default_rng(42)
    ax_tl.scatter(
        non_comp["year_"] + rng.uniform(-0.22, 0.22, len(non_comp)),
        non_comp["historical_kde_surprisal"],
        s=10,
        color="#cbd5e1",
        alpha=0.55,
        edgecolors="none",
        zorder=2,
        label="Other Fires (Below Centroid in Size or Density)",
    )
    sc_c = ax_tl.scatter(
        compound["year_"] + rng.uniform(-0.18, 0.18, len(compound)),
        compound["historical_kde_surprisal"],
        c=compound["log_density"],
        cmap="YlOrRd",
        vmin=0.0,
        vmax=3.5,
        s=26,
        alpha=0.82,
        edgecolor="#0f172a",
        linewidth=0.35,
        zorder=4,
        label="Upper-Right Compound Fires (Large & Dense)",
    )

    # Annual 95th percentile trendline for upper-right compound novelty
    ann_q95 = compound.groupby("year_")["historical_kde_surprisal"].quantile(0.95).reindex(years)
    ann_q95_roll = ann_q95.rolling(window=3, min_periods=1, center=True).mean()
    ax_tl.plot(
        years,
        ann_q95_roll.to_numpy(),
        color=ACCENT_BLUE,
        linewidth=2.4,
        zorder=6,
        label="3-Yr Rolling 95th Percentile Compound Novelty",
        path_effects=[pe.withStroke(linewidth=4.0, foreground=LIGHT_BG)],
    )

    # Callout standout historically unprecedented compound fires across the timeline
    timeline_callouts = [
        ("WITCH", 2007, "Witch (2007)", (-0.7, 0.65), "center"),
        ("STATION", 2009, "Station (2009)", (0.4, 0.55), "left"),
        ("POINSETTIA", 2014, "Poinsettia (2014)", (-0.8, 0.62), "center"),
        ("THOMAS", 2017, "Thomas (2017)", (-1.3, 0.45), "right"),
        ("WOOLSEY", 2018, "Woolsey (2018)", (0.4, 0.68), "left"),
        ("HENNESSEY", 2020, "Hennessey (2020)", (0.5, 0.55), "left"),
        ("EATON", 2025, "Eaton (2025)", (-0.8, 0.52), "right"),
        ("PALISADES", 2025, "Palisades (2025)", (-1.3, -0.05), "right"),
    ]
    for fname, fyr, disp_lbl, (dx, dy), ha in timeline_callouts:
        m = compound[
            (compound["fire_name"].fillna("").str.upper().str.strip() == fname)
            & (compound["year_"] == fyr)
        ]
        if m.empty:
            continue
        r = m.iloc[0]
        px, py = float(r["year_"]), float(r["historical_kde_surprisal"])
        ax_tl.scatter([px], [py], s=62, color=ACCENT_CRIMSON, edgecolor=TEXT_COLOR, linewidth=1.2, zorder=9)
        ax_tl.annotate(
            disp_lbl,
            xy=(px, py),
            xytext=(px + dx, py + dy),
            fontsize=7.9,
            fontweight="bold",
            color=TEXT_COLOR,
            ha=ha,
            va="center",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": CARD_BG, "edgecolor": ACCENT_CRIMSON, "alpha": 0.95, "linewidth": 0.9},
            arrowprops={"arrowstyle": "->", "color": ACCENT_CRIMSON, "lw": 1.0},
            zorder=10,
        )

    ax_tl.set_xlim(years[0] - 0.8, years[-1] + 0.9)
    ax_tl.set_ylim(0.55, 4.15)
    n_clipped = int((non_comp["historical_kde_surprisal"] > 4.15).sum())
    if n_clipped > 0:
        ax_tl.text(
            0.992,
            0.96,
            f"Note: {n_clipped} non-compound outliers > 4.15 above y-limit",
            transform=ax_tl.transAxes,
            fontsize=7.6,
            color=MUTED_TEXT,
            ha="right",
            va="top",
            style="italic",
        )
    ax_tl.set_xticks(years)
    ax_tl.set_xticklabels([str(y) if (y % 2 == 1 or y == years[-1]) else "" for y in years], fontsize=9.2, fontweight="bold")
    ax_tl.set_xlabel("Fire Year (Evaluated Strictly Against Prior-Years 2000 to Year−1 KDE)", fontsize=10.5, fontweight="bold", labelpad=6)
    ax_tl.set_ylabel("Historical KDE Surprisal\n[-log₁₀ f(<Y)]", fontsize=10.5, fontweight="bold")
    ax_tl.set_title("Temporal Trajectory of Out-of-Sample Historical Wildfire Novelty (2005–2025)", fontsize=12.2, fontweight="bold", pad=10)
    ax_tl.legend(loc="upper left", ncol=3, frameon=True, facecolor=CARD_BG, edgecolor=GRID_COLOR, fontsize=8.4)

    # ---- Bottom Panel: Cross-Metric Comparison (Mahalanobis D vs. Historical KDE Surprisal) ----
    _style_light_axes(ax_cmp, grid_axis="both")
    sc2 = ax_cmp.scatter(
        compound["mahalanobis_d"],
        compound["historical_kde_surprisal"],
        c=compound["year_"],
        cmap="plasma_r",
        vmin=int(compound["year_"].min()),
        vmax=int(compound["year_"].max()),
        s=np.clip(np.sqrt(compound["impacted_population"]) * 1.1 + 14, 16, 220),
        alpha=0.78,
        edgecolor=TEXT_COLOR,
        linewidth=0.45,
        zorder=4,
    )
    ax_cmp.axvline(3.0, color=BORDER_COLOR, linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)

    cmp_callouts = [
        ("THOMAS", 2017, "Thomas (2017)", (0.16, 0.25), "left"),
        ("EATON", 2025, "Eaton (2025)", (-0.30, 0.34), "right"),
        ("HENNESSEY", 2020, "Hennessey (2020)", (0.20, 0.08), "left"),
        ("WOOLSEY", 2018, "Woolsey (2018)", (-0.18, 0.56), "right"),
        ("STATION", 2009, "Station (2009)", (-0.32, 0.16), "right"),
        ("CAMP", 2018, "Camp (2018)", (0.22, -0.02), "left"),
        ("PALISADES", 2025, "Palisades (2025)", (-0.28, -0.62), "right"),
        ("WITCH", 2007, "Witch (2007)", (0.22, -0.18), "left"),
        ("POINSETTIA", 2014, "Poinsettia (2014)", (-0.35, 0.45), "right"),
    ]
    for fname, fyr, disp_lbl, (dx, dy), ha in cmp_callouts:
        m = compound[
            (compound["fire_name"].fillna("").str.upper().str.strip() == fname)
            & (compound["year_"] == fyr)
        ]
        if m.empty:
            continue
        r = m.iloc[0]
        px, py = float(r["mahalanobis_d"]), float(r["historical_kde_surprisal"])
        ax_cmp.annotate(
            disp_lbl,
            xy=(px, py),
            xytext=(px + dx, py + dy),
            fontsize=8.0,
            fontweight="bold",
            color=TEXT_COLOR,
            ha=ha,
            va="center",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": CARD_BG, "edgecolor": TEXT_COLOR, "alpha": 0.95, "linewidth": 0.85},
            arrowprops={"arrowstyle": "->", "color": TEXT_COLOR, "lw": 0.95},
            zorder=10,
        )

    ax_cmp.set_xlim(0.5, 4.62)
    ax_cmp.set_ylim(0.55, 3.65)
    ax_cmp.set_xlabel("Robust Mahalanobis Distance [σ]  (Option #2: Absolute Covariance-Adjusted Anomaly)", fontsize=10.5, fontweight="bold", labelpad=7)
    ax_cmp.set_ylabel("Historical 2D KDE Surprisal [-log₁₀ f(<Y)]\n(Option #4: Unprecedentedness)", fontsize=10.2, fontweight="bold")
    ax_cmp.set_title("Cross-Metric Diagnostic: Absolute Mahalanobis Anomaly vs. Historical Unprecedentedness (Marker Size ∝ √Impacted Pop)", fontsize=11.8, fontweight="bold", pad=10)

    cax2 = ax_cmp.inset_axes([0.74, 0.13, 0.23, 0.032])
    cbar2 = fig.colorbar(sc2, cax=cax2, orientation="horizontal")
    cbar2.set_label("Fire Year", fontsize=8.2, fontweight="bold", color=TEXT_COLOR, labelpad=3.0)
    cbar2.set_ticks([2005, 2010, 2015, 2020, 2025])
    cbar2.ax.tick_params(labelsize=7.6, colors=TEXT_COLOR)

    fig.suptitle(
        "Option #4 Diagnostic: Out-of-Sample Historical 2D KDE Novelty & Cross-Metric Anomaly Comparison (2005–2025)",
        fontsize=14.2,
        fontweight="bold",
        color=TEXT_COLOR,
        y=0.96,
    )
    fig.text(
        0.5,
        0.916,
        "Each Fire Scored Against the Joint 2D KDE Fitted Strictly on Prior Years (2000 through Year−1)  |  5-Year Baseline Burn-In (2000–2004)",
        fontsize=9.8,
        color=MUTED_TEXT,
        ha="center",
        va="top",
    )

    out_path = out_dir / "wildfire_historical_kde_novelty_diagnostics.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=LIGHT_BG)
    plt.close(fig)
    return out_path


def run_anomaly_diagnostics(
    data_dir: Path = DATA_DIR,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    tables_dir: Path = DEFAULT_TABLES_DIR,
    density_weight: float = 0.67,
    callout_threshold: float | None = None,
    render_kde_figure: bool = False,
    fig_stem: str | None = None,
) -> dict[str, Any]:
    """Compute Mahalanobis + Historical KDE novelty scores, export CSV, and render Figure 9."""
    df, meta = compute_fire_anomalies(
        data_dir=data_dir,
        tables_dir=tables_dir,
        density_weight=density_weight,
    )
    mu = np.array([meta["robust_mu_log_density"], meta["robust_mu_log_area"]])
    cov = np.array(meta["robust_cov"])
    fig_mahal = plot_mahalanobis_anomaly_diagnostics(
        df,
        mu,
        cov,
        density_weight=density_weight,
        callout_threshold=callout_threshold,
        figures_dir=figures_dir,
        fig_stem=fig_stem,
    )
    out: dict[str, Any] = {
        **meta,
        "mahalanobis_diagnostic_png": str(fig_mahal),
    }
    if render_kde_figure:
        fig_kde = plot_historical_kde_novelty_diagnostics(df, figures_dir=figures_dir)
        out["historical_kde_diagnostic_png"] = str(fig_kde)
    return out
