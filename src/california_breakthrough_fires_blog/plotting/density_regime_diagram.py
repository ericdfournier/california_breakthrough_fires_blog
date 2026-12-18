"""Generate a clean, publication-grade light-theme conceptual SVG (and matching PNG)
illustrating the physical, morphological, building-code, and regulatory rationale behind
the six uniform 1-decade population density regime thresholds used across grid_fire:

  - Wildland     (< 0.1 persons / km²)
  - Rural        (0.1 – 1 persons / km²)
  - Exurban      (1 – 10 persons / km²)
  - Suburban     (10 – 100 persons / km²)
  - Urban        (100 – 1,000 persons / km²)
  - Dense Urban  (1,000+ persons / km²)
"""

from __future__ import annotations

import logging
from pathlib import Path
from xml.sax.saxutils import escape

from california_breakthrough_fires_blog.config import DEFAULT_FIGURES_DIR
from california_breakthrough_fires_blog.plotting.svg_utils import rasterize_svg_to_png

logger = logging.getLogger(__name__)

# Light Publication Theme & exact grid_fire 6-regime palette
BG_WHITE = "#ffffff"
SUBTLE_BG = "#f8fafc"
BORDER = "#cbd5e1"
BORDER_DARK = "#64748b"
INK = "#0f172a"
MUTED = "#475569"

REGIMES = [
    {
        "name": "Wildland",
        "range": "< 0.1 /km²",
        "log_range": "log₁₀ ρ < −1",
        "color": "#2563eb",
        "tint": "#eff6ff",
        "text_dark": "#1e40af",
        "morphology": ("Unbroken wildland fuels;", "virtually uninhabited terrain"),
        "fire_mech": ("Vegetative surface & crown", "spread; terrain/wind driven"),
        "building": ("Rare remote outposts,", "lookouts & utility assets"),
        "fhsz": ("FRA / SRA · High–Very High", "FHSZ; wildland suppression"),
    },
    {
        "name": "Rural",
        "range": "0.1 – 1 /km²",
        "log_range": "−1 ≤ log₁₀ ρ < 0",
        "color": "#0891b2",
        "tint": "#ecfeff",
        "text_dark": "#155e75",
        "morphology": ("Sparse ranches, homesteads", "& isolated timber cabins"),
        "fire_mech": ("Continuous wildland spread", "with isolated asset ignition"),
        "building": ("Legacy timber & ag sheds;", "limited hydrant coverage"),
        "fhsz": ("FRA / SRA · Very High FHSZ;", "long response distances"),
    },
    {
        "name": "Exurban",
        "range": "1 – 10 /km²",
        "log_range": "0 ≤ log₁₀ ρ < 1",
        "color": "#16a34a",
        "tint": "#f0fdf4",
        "text_dark": "#166534",
        "morphology": ("Intermix WUI; large-lot", "homes embedded in canopy"),
        "fire_mech": ("Direct flame contact, radiant", "heat & local ember showers"),
        "building": ("Mixed vintage; Ch. 7A WUI", "code on post-2008 builds"),
        "fhsz": ("SRA · Very High FHSZ;", "egress & defensible space"),
    },
    {
        "name": "Suburban",
        "range": "10 – 100 /km²",
        "log_range": "1 ≤ log₁₀ ρ < 2",
        "color": "#f59e0b",
        "tint": "#fffbeb",
        "text_dark": "#b45309",
        "morphology": ("Foothill / interface WUI;", "towns bordering wildlands"),
        "fire_mech": ("Wind-driven ember cast &", "edge-to-subdivision ignition"),
        "building": ("Pre-2008 tract wood-frame", "vs. Class-A roofs & vents"),
        "fhsz": ("SRA / LRA edge · Moderate–", "Very High FHSZ transition"),
    },
    {
        "name": "Urban",
        "range": "100 – 1,000 /km²",
        "log_range": "2 ≤ log₁₀ ρ < 3",
        "color": "#ea580c",
        "tint": "#fff7ed",
        "text_dark": "#9a3412",
        "morphology": ("Continuous urban-fringe", "tracts (Eaton, Palisades)"),
        "fire_mech": ("Ember storms & structure-", "to-structure conflagration"),
        "building": ("Dense single-family lots", "(< 5–10 m); radiant spread"),
        "fhsz": ("LRA · High–Very High FHSZ", "urban-edge corridors"),
    },
    {
        "name": "Dense Urban",
        "range": "1,000+ /km²",
        "log_range": "log₁₀ ρ ≥ 3",
        "color": "#dc2626",
        "tint": "#fef2f2",
        "text_dark": "#991b1b",
        "morphology": ("Compact urban core; tight", "setbacks & multi-family"),
        "fire_mech": ("Localized brush/corridor", "fires; high exposure density"),
        "building": ("Tight lot spacing (< 3–5 m);", "commercial & infill stock"),
        "fhsz": ("LRA · Largely unzoned core", "(historical FHSZ blind spot)"),
    },
]


def _tree_svg(cx: float, base_y: float, scale: float = 1.0, fill: str = "#15803d") -> str:
    """Render a clean, minimal stylized conifer silhouette."""
    h1 = 22 * scale
    w1 = 9 * scale
    trunk_h = 5 * scale
    trunk_w = 2.4 * scale
    return (
        f'<rect x="{cx - trunk_w/2:.1f}" y="{base_y - trunk_h:.1f}" width="{trunk_w:.1f}" height="{trunk_h:.1f}" fill="#78350f"/>'
        f'<polygon points="{cx:.1f},{base_y - trunk_h - h1:.1f} {cx - w1:.1f},{base_y - trunk_h:.1f} {cx + w1:.1f},{base_y - trunk_h:.1f}" '
        f'fill="{fill}" fill-opacity="0.82"/>'
    )


def _house_svg(
    x: float,
    base_y: float,
    w: float,
    h: float,
    roof_h: float,
    wall: str = "#f8fafc",
    roof: str = "#475569",
) -> str:
    """Render a crisp architectural pitched-roof house elevation."""
    return (
        f'<rect x="{x:.1f}" y="{base_y - h:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{wall}" stroke="#334155" stroke-width="0.95"/>'
        f'<polygon points="{x - 1.8:.1f},{base_y - h:.1f} {x + w/2:.1f},{base_y - h - roof_h:.1f} {x + w + 1.8:.1f},{base_y - h:.1f}" '
        f'fill="{roof}" stroke="#334155" stroke-width="0.85"/>'
    )


def _building_svg(x: float, base_y: float, w: float, h: float, fill: str = "#e2e8f0") -> str:
    """Render a flat-roof multi-story urban building with subtle window grid."""
    out = [
        f'<rect x="{x:.1f}" y="{base_y - h:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" stroke="#334155" stroke-width="0.95"/>'
    ]
    rows = max(2, int((h - 8) // 10))
    cols = max(2, int((w - 6) // 8))
    dx = (w - 6) / cols
    dy = (h - 8) / rows
    for r in range(rows):
        for c in range(cols):
            wx = x + 4 + c * dx
            wy = base_y - h + 5 + r * dy
            out.append(
                f'<rect x="{wx:.1f}" y="{wy:.1f}" width="{max(2.2, dx - 3.2):.1f}" height="{max(2.8, dy - 3.8):.1f}" fill="#94a3b8" fill-opacity="0.65"/>'
            )
    return "".join(out)


def build_density_regime_svg() -> str:
    """Build the 6-regime conceptual SVG illustrating density regime threshold rationale."""
    n_cols = len(REGIMES)
    pad_x = 18
    row_lbl_w = 144
    col_w = 224
    W = pad_x + row_lbl_w + n_cols * col_w + pad_x  # 1524 px
    H = 660

    grid_x0 = pad_x + row_lbl_w
    grid_w = n_cols * col_w
    font_stack = "'Helvetica Neue', Helvetica, Arial, -apple-system, sans-serif"

    # Vertical layout anchors
    band_y = 56
    band_h = 54
    scene_y = 122
    scene_h = 166
    plan_y = 296
    plan_h = 56
    tbl_y = 368
    row_h = 49
    footer_y = tbl_y + 4 * row_h + 24

    parts: list[str] = []
    parts.append(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <style>
      .title {{ font-family: {font_stack}; font-size: 20.5px; font-weight: 700; fill: {INK}; }}
      .reg-name {{ font-family: {font_stack}; font-size: 13.8px; font-weight: 700; fill: #ffffff; }}
      .reg-range {{ font-family: {font_stack}; font-size: 10.2px; font-weight: 500; fill: #ffffff; opacity: 0.95; }}
      .cut-pill {{ font-family: {font_stack}; font-size: 9.8px; font-weight: 700; fill: {INK}; }}
      .row-lbl {{ font-family: {font_stack}; font-size: 11px; font-weight: 700; fill: {INK}; }}
      .row-sub {{ font-family: {font_stack}; font-size: 9.6px; font-weight: 400; fill: {MUTED}; }}
      .cell-txt {{ font-family: {font_stack}; font-size: 10.4px; font-weight: 400; fill: {INK}; }}
    </style>

    <clipPath id="clip-scene">
      <rect x="{grid_x0}" y="{scene_y}" width="{grid_w}" height="{scene_h}" rx="6" ry="6"/>
    </clipPath>

    <linearGradient id="sky-grad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#eff6ff"/>
      <stop offset="50%" stop-color="#f8fafc"/>
      <stop offset="100%" stop-color="#fef2f2"/>
    </linearGradient>

    <marker id="arr-right" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#dc2626"/>
    </marker>
    <marker id="arr-left" viewBox="0 0 10 10" refX="2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 9 1.5 L 1 5 L 9 8.5 z" fill="#2563eb"/>
    </marker>
  </defs>

  <!-- Canvas -->
  <rect x="0" y="0" width="{W}" height="{H}" fill="{BG_WHITE}"/>

  <!-- Header -->
  <g id="header">
    <text x="{pad_x}" y="31" class="title">Physical &amp; Regulatory Rationale for 1-Decade Population Density Regime Thresholds</text>
    <line x1="{pad_x}" y1="44" x2="{W - pad_x}" y2="44" stroke="{BORDER}" stroke-width="1"/>
  </g>
"""
    )

    # =========================================================================
    # ROW 1: REGIME HEADER BANDS & LOG10 CUTOFF PILLS
    # =========================================================================
    parts.append('  <g id="regime-bands">\n')
    parts.append(
        f'    <text x="{pad_x}" y="{band_y + 23}" class="row-lbl">Density Regime</text>\n'
        f'    <text x="{pad_x}" y="{band_y + 39}" class="row-sub">1-decade log₁₀ steps</text>\n'
    )
    for i, r in enumerate(REGIMES):
        cx = grid_x0 + i * col_w
        parts.append(
            f'    <rect x="{cx + 2}" y="{band_y}" width="{col_w - 4}" height="{band_h}" rx="5" fill="{r["color"]}" fill-opacity="0.90"/>\n'
            f'    <text x="{cx + col_w/2}" y="{band_y + 22}" text-anchor="middle" class="reg-name">{r["name"]}</text>\n'
            f'    <text x="{cx + col_w/2}" y="{band_y + 40}" text-anchor="middle" class="reg-range">{escape(r["range"])}  ({escape(r["log_range"])})</text>\n'
        )
    parts.append("  </g>\n")

    # =========================================================================
    # ROW 2: CONTINUOUS LANDSCAPE & URBAN MORPHOLOGY CROSS-SECTION
    # =========================================================================
    ground_y = scene_y + scene_h - 24
    parts.append('  <g id="morphology-cross-section">\n')
    parts.append(
        f'    <text x="{pad_x}" y="{scene_y + 74}" class="row-lbl">Built &amp; Fuel</text>\n'
        f'    <text x="{pad_x}" y="{scene_y + 90}" class="row-lbl">Morphology</text>\n'
        f'    <text x="{pad_x}" y="{scene_y + 107}" class="row-sub">Elevation profile</text>\n'
    )

    parts.append('    <g clip-path="url(#clip-scene)">\n')
    parts.append(
        f'      <rect x="{grid_x0}" y="{scene_y}" width="{grid_w}" height="{scene_h}" fill="url(#sky-grad)"/>\n'
    )
    for i, r in enumerate(REGIMES):
        cx = grid_x0 + i * col_w
        parts.append(
            f'      <rect x="{cx}" y="{scene_y}" width="{col_w}" height="{scene_h}" fill="{r["tint"]}" fill-opacity="0.55"/>\n'
        )

    # Rolling mountain-to-basin topography fading into flat urban plain
    parts.append(
        f'      <path d="M {grid_x0},{ground_y} '
        f'Q {grid_x0 + 130},{scene_y + 38} {grid_x0 + 280},{scene_y + 78} '
        f'T {grid_x0 + 580},{scene_y + 104} '
        f'Q {grid_x0 + 740},{scene_y + 124} {grid_x0 + 880},{ground_y} '
        f'L {grid_x0 + grid_w},{ground_y} L {grid_x0 + grid_w},{scene_y + scene_h} L {grid_x0},{scene_y + scene_h} Z" '
        f'fill="#e2e8f0" fill-opacity="0.45"/>\n'
    )
    # Ground strip transitioning from forest green to paved urban gray
    ground_colors = ["#bbf7d0", "#d1fae5", "#dcfce7", "#e5e7eb", "#e2e8f0", "#cbd5e1"]
    for i, gcol in enumerate(ground_colors):
        parts.append(
            f'      <rect x="{grid_x0 + i * col_w}" y="{ground_y}" width="{col_w}" height="24" fill="{gcol}"/>\n'
        )
    parts.append(
        f'      <line x1="{grid_x0}" y1="{ground_y}" x2="{grid_x0 + grid_w}" y2="{ground_y}" stroke="#64748b" stroke-width="1.2"/>\n'
    )

    # Zone 1: Wildland (unbroken dense forest)
    z1 = grid_x0
    for tx, sc in [(16, 1.25), (38, 1.40), (62, 1.15), (86, 1.35), (110, 1.20), (134, 1.42), (158, 1.15), (182, 1.30), (206, 1.25)]:
        parts.append("      " + _tree_svg(z1 + tx, ground_y, scale=sc, fill="#1d4ed8") + "\n")

    # Zone 2: Rural (continuous forest + 1 isolated ranch cabin)
    z2 = grid_x0 + col_w
    for tx, sc in [(18, 1.20), (42, 1.35), (68, 1.10), (96, 1.25), (160, 1.30), (186, 1.15), (208, 1.22)]:
        parts.append("      " + _tree_svg(z2 + tx, ground_y, scale=sc, fill="#0f766e") + "\n")
    parts.append("      " + _house_svg(z2 + 118, ground_y, w=22, h=14, roof_h=8, wall="#ffffff", roof="#0891b2") + "\n")

    # Zone 3: Exurban (intermix WUI: dispersed large-lot homes embedded among trees)
    z3 = grid_x0 + 2 * col_w
    for tx, sc in [(20, 1.15), (42, 1.00), (96, 1.18), (156, 1.12), (206, 1.05)]:
        parts.append("      " + _tree_svg(z3 + tx, ground_y, scale=sc, fill="#15803d") + "\n")
    parts.append("      " + _house_svg(z3 + 56, ground_y, w=26, h=16, roof_h=9, wall="#ffffff", roof="#16a34a") + "\n")
    parts.append("      " + _house_svg(z3 + 114, ground_y, w=26, h=16, roof_h=9, wall="#ffffff", roof="#16a34a") + "\n")
    parts.append("      " + _house_svg(z3 + 170, ground_y, w=24, h=15, roof_h=8, wall="#ffffff", roof="#16a34a") + "\n")

    # Zone 4: Suburban (interface WUI: edge trees + spaced subdivision homes)
    z4 = grid_x0 + 3 * col_w
    parts.append("      " + _tree_svg(z4 + 14, ground_y, scale=1.05, fill="#15803d") + "\n")
    parts.append("      " + _tree_svg(z4 + 32, ground_y, scale=0.85, fill="#15803d") + "\n")
    for hx in [50, 92, 134, 176]:
        parts.append("      " + _house_svg(z4 + hx, ground_y, w=28, h=18, roof_h=9, wall="#ffffff", roof="#f59e0b") + "\n")

    # Zone 5: Urban (tightly spaced continuous residential/low-rise tracts + radiant heat cues)
    z5 = grid_x0 + 4 * col_w
    for hx in [10, 44, 78, 112, 146, 180]:
        parts.append("      " + _house_svg(z5 + hx, ground_y, w=28, h=21, roof_h=9, wall="#fff7ed", roof="#ea580c") + "\n")
    for rx in [39, 73, 107, 141, 175]:
        parts.append(
            f'      <line x1="{z5 + rx}" y1="{ground_y - 12}" x2="{z5 + rx + 4}" y2="{ground_y - 12}" stroke="#ea580c" stroke-width="1.8"/>\n'
        )

    # Zone 6: Dense Urban (compact multi-story urban blocks + radiant heat transfer)
    z6 = grid_x0 + 5 * col_w
    urban_blocks = [
        (10, 30, 50),
        (45, 34, 70),
        (84, 30, 56),
        (119, 36, 86),
        (160, 28, 62),
        (193, 24, 76),
    ]
    for bx, bw, bh in urban_blocks:
        parts.append("      " + _building_svg(z6 + bx, ground_y, w=bw, h=bh, fill="#f1f5f9") + "\n")
    for rx, ry in [(41, 26), (80, 30), (115, 34), (156, 28)]:
        parts.append(
            f'      <line x1="{z6 + rx}" y1="{ground_y - ry}" x2="{z6 + rx + 4}" y2="{ground_y - ry}" stroke="#dc2626" stroke-width="2.0"/>\n'
        )

    parts.append("    </g>\n")
    parts.append(
        f'    <rect x="{grid_x0}" y="{scene_y}" width="{grid_w}" height="{scene_h}" rx="6" fill="none" stroke="{BORDER}" stroke-width="1.1"/>\n'
    )
    parts.append("  </g>\n")

    # =========================================================================
    # ROW 3: PLAN-VIEW PARCEL / FOOTPRINT DENSITY STRIP
    # =========================================================================
    parts.append('  <g id="plan-view-footprints">\n')
    parts.append(
        f'    <text x="{pad_x}" y="{plan_y + 24}" class="row-lbl">Plan-View Spacing</text>\n'
        f'    <text x="{pad_x}" y="{plan_y + 40}" class="row-sub">Building footprints</text>\n'
    )
    parts.append(
        f'    <rect x="{grid_x0}" y="{plan_y}" width="{grid_w}" height="{plan_h}" rx="5" fill="{SUBTLE_BG}" stroke="{BORDER}" stroke-width="1.0"/>\n'
    )

    # Wildland: 1 tiny remote dot
    parts.append(f'    <rect x="{z1 + 112}" y="{plan_y + 26}" width="4" height="4" rx="1" fill="#2563eb"/>\n')
    # Rural: 2 isolated ranch dots
    for fx, fy in [(58, 22), (164, 34)]:
        parts.append(f'    <rect x="{z2 + fx}" y="{plan_y + fy}" width="6" height="5" rx="1" fill="#0891b2"/>\n')
    # Exurban: scattered large lots
    for fx, fy in [(24, 16), (72, 34), (118, 14), (164, 32), (196, 18), (48, 38), (140, 38)]:
        parts.append(f'    <rect x="{z3 + fx}" y="{plan_y + fy}" width="7" height="6" rx="1" fill="#16a34a"/>\n')
    # Suburban: structured subdivision rows along street
    for row_off in (12, 34):
        for k in range(7):
            parts.append(
                f'    <rect x="{z4 + 14 + k * 29}" y="{plan_y + row_off}" width="13" height="9" rx="1" fill="#f59e0b" fill-opacity="0.88"/>\n'
            )
    parts.append(
        f'    <line x1="{z4 + 8}" y1="{plan_y + 27.5}" x2="{z4 + col_w - 8}" y2="{plan_y + 27.5}" stroke="#cbd5e1" stroke-width="2.0"/>\n'
    )
    # Urban: tighter double rows along urban grid
    for row_off in (10, 34):
        for k in range(10):
            parts.append(
                f'    <rect x="{z5 + 10 + k * 21}" y="{plan_y + row_off}" width="14" height="10" rx="1" fill="#ea580c" fill-opacity="0.88"/>\n'
            )
    parts.append(
        f'    <line x1="{z5 + 8}" y1="{plan_y + 27.5}" x2="{z5 + col_w - 8}" y2="{plan_y + 27.5}" stroke="#cbd5e1" stroke-width="2.0"/>\n'
    )
    # Dense Urban: tight multi-block grid
    for row_off in (9, 25, 41):
        for k in range(8):
            parts.append(
                f'    <rect x="{z6 + 10 + k * 26}" y="{plan_y + row_off}" width="21" height="10" rx="1" fill="#dc2626" fill-opacity="0.86"/>\n'
            )
    parts.append("  </g>\n")

    # =========================================================================
    # VERTICAL THRESHOLD CUTOFF LINES & LABELS (0.1, 1, 10, 100, 1,000 /km²)
    # =========================================================================
    cutoffs = [
        (grid_x0 + col_w, "0.1 /km²"),
        (grid_x0 + 2 * col_w, "1 /km²"),
        (grid_x0 + 3 * col_w, "10 /km²"),
        (grid_x0 + 4 * col_w, "100 /km²"),
        (grid_x0 + 5 * col_w, "1,000 /km²"),
    ]
    parts.append('  <g id="threshold-cutoffs">\n')
    for cx, clbl in cutoffs:
        pill_w = 64 if len(clbl) >= 9 else 54
        parts.append(
            f'    <line x1="{cx}" y1="{band_y + band_h}" x2="{cx}" y2="{tbl_y + 4 * row_h}" '
            f'stroke="{BORDER_DARK}" stroke-width="1.2" stroke-dasharray="4,3"/>\n'
            f'    <rect x="{cx - pill_w/2:.1f}" y="{band_y + band_h - 10}" width="{pill_w}" height="20" rx="10" fill="{BG_WHITE}" stroke="{INK}" stroke-width="1.15"/>\n'
            f'    <text x="{cx}" y="{band_y + band_h + 3.5}" text-anchor="middle" class="cut-pill">{clbl}</text>\n'
        )
    parts.append("  </g>\n")

    # =========================================================================
    # ROW 4: CLEAN ATTRIBUTE MATRIX
    # =========================================================================
    matrix_rows = [
        ("WUI & Urban", "Morphology", "morphology"),
        ("Dominant Fire", "Propagation Mode", "fire_mech"),
        ("Building Stock &", "Code Regime", "building"),
        ("CAL FIRE FHSZ &", "Jurisdiction", "fhsz"),
    ]
    parts.append('  <g id="rationale-matrix">\n')
    for r_idx, (lbl1, lbl2, key) in enumerate(matrix_rows):
        ry = tbl_y + r_idx * row_h
        if r_idx % 2 == 0:
            parts.append(
                f'    <rect x="{pad_x}" y="{ry}" width="{W - 2 * pad_x}" height="{row_h}" fill="{SUBTLE_BG}"/>\n'
            )
        parts.append(
            f'    <line x1="{pad_x}" y1="{ry}" x2="{W - pad_x}" y2="{ry}" stroke="{BORDER}" stroke-width="0.8"/>\n'
            f'    <text x="{pad_x + 4}" y="{ry + 21}" class="row-lbl">{escape(lbl1)}</text>\n'
            f'    <text x="{pad_x + 4}" y="{ry + 36}" class="row-lbl">{escape(lbl2)}</text>\n'
        )
        for c_idx, reg in enumerate(REGIMES):
            cx = grid_x0 + c_idx * col_w
            line1, line2 = reg[key]
            parts.append(
                f'    <text x="{cx + 10}" y="{ry + 21}" class="cell-txt">{escape(line1)}</text>\n'
                f'    <text x="{cx + 10}" y="{ry + 36}" class="cell-txt">{escape(line2)}</text>\n'
            )
    parts.append(
        f'    <line x1="{pad_x}" y1="{tbl_y + 4 * row_h}" x2="{W - pad_x}" y2="{tbl_y + 4 * row_h}" stroke="{BORDER}" stroke-width="0.9"/>\n'
    )
    parts.append("  </g>\n")

    # =========================================================================
    # BOTTOM DIRECTIONAL GRADIENT STRIP & ACRONYM DEFINITIONS
    # =========================================================================
    mid_x = grid_x0 + 3 * col_w
    abbrev_y = footer_y + 28
    parts.append(
        f"""  <g id="bottom-gradients">
    <line x1="{grid_x0 + 6}" y1="{footer_y - 4}" x2="{mid_x - 16}" y2="{footer_y - 4}" stroke="#2563eb" stroke-width="2.0" marker-start="url(#arr-left)"/>
    <text x="{(grid_x0 + mid_x)/2}" y="{footer_y + 12}" text-anchor="middle" font-family="{font_stack}" font-size="10.8" font-weight="600" fill="#1e40af">Increasing Wildland Fuel Continuity &amp; Burned Area</text>

    <line x1="{mid_x + 16}" y1="{footer_y - 4}" x2="{grid_x0 + grid_w - 6}" y2="{footer_y - 4}" stroke="#dc2626" stroke-width="2.0" marker-end="url(#arr-right)"/>
    <text x="{(mid_x + grid_x0 + grid_w)/2}" y="{footer_y + 12}" text-anchor="middle" font-family="{font_stack}" font-size="10.8" font-weight="600" fill="#991b1b">Increasing Structural Density, Population Exposure &amp; Conflagration Risk</text>
  </g>

  <g id="acronym-definitions">
    <line x1="{pad_x}" y1="{abbrev_y - 6}" x2="{W - pad_x}" y2="{abbrev_y - 6}" stroke="{BORDER}" stroke-width="0.8"/>
    <text x="{pad_x}" y="{abbrev_y + 9}" font-family="{font_stack}" font-size="9.5" fill="{MUTED}"><tspan font-weight="700" fill="{INK}">Acronyms &amp; Symbols:</tspan>  <tspan font-weight="600" fill="{INK}">WUI</tspan> = Wildland–Urban Interface  ·  <tspan font-weight="600" fill="{INK}">CAL FIRE</tspan> = California Department of Forestry and Fire Protection  ·  <tspan font-weight="600" fill="{INK}">FHSZ</tspan> = Fire Hazard Severity Zone  ·  <tspan font-weight="600" fill="{INK}">Ch. 7A</tspan> = California Building Code Chapter 7A (WUI Construction)</text>
    <text x="{pad_x}" y="{abbrev_y + 23}" font-family="{font_stack}" font-size="9.5" fill="{MUTED}"><tspan font-weight="600" fill="{INK}">FRA</tspan> = Federal Responsibility Area  ·  <tspan font-weight="600" fill="{INK}">SRA</tspan> = State Responsibility Area  ·  <tspan font-weight="600" fill="{INK}">LRA</tspan> = Local Responsibility Area  ·  <tspan font-weight="600" fill="{INK}">ρ</tspan> = Area-weighted burned-area population density (persons / km²)</text>
  </g>
</svg>
"""
    )

    return "".join(parts)


def render_density_regime_svg(
    stem: str = "fig05_population_density_regime_rationale",
    png_width: int = 3048,
    output_dir: Path = DEFAULT_FIGURES_DIR,
) -> tuple[Path, Path]:
    """Write the conceptual density-regime rationale SVG and high-res PNG."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_str = build_density_regime_svg()
    svg_path = out_dir / f"{stem}.svg"
    svg_path.write_text(svg_str, encoding="utf-8")
    logger.info("Saved density regime rationale SVG to %s", svg_path)

    png_path = out_dir / f"{stem}.png"
    rasterize_svg_to_png(svg_path, png_path, width=png_width)
    return svg_path, png_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    svg_p, png_p = render_density_regime_svg()
    print(f"Rendered SVG: {svg_p}")
    if png_p:
        print(f"Rendered PNG: {png_p}")
