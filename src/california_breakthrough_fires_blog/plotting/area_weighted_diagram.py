"""Generate a streamlined, publication-grade light-theme conceptual SVG diagram
illustrating area-weighted spatial interpolation of burned-area population density.

Three minimal horizontal stages on a clean white canvas:
  1. Spatial Overlay (Census block groups BG_i + wildfire perimeter F)
  2. Polygon Intersection (clipped fragments f_i with area a_i -> p_i = min(a_i/A_i, 1) * P_i)
  3. Area-Weighted Re-Aggregation (area share vs. population share -> rho_F = sum(p_i) / sum(a_i))
"""

from __future__ import annotations

import logging
from pathlib import Path

from california_breakthrough_fires_blog.config import DEFAULT_FIGURES_DIR
from california_breakthrough_fires_blog.plotting.svg_utils import rasterize_svg_to_png

logger = logging.getLogger(__name__)

# Light Publication Theme palette
BG_WHITE = "#ffffff"
SUBTLE_BG = "#f8fafc"
BORDER = "#cbd5e1"
BORDER_DARK = "#64748b"
INK = "#0f172a"
MUTED = "#475569"
FIRE_RED = "#dc2626"
FIRE_STROKE = "#b91c1c"
ACCENT_BLUE = "#0284c7"

REGIMES = [
    {
        "id": "f1",
        "sym": "f₁",
        "bg": "BG₁",
        "label": "Rural",
        "fill_light": "#cffafe",
        "fill_strong": "#0891b2",
        "text_dark": "#155e75",
        "area_pct": 50.0,
        "pop_pct": 0.02,
    },
    {
        "id": "f2",
        "sym": "f₂",
        "bg": "BG₂",
        "label": "Exurban",
        "fill_light": "#dcfce7",
        "fill_strong": "#15803d",
        "text_dark": "#166534",
        "area_pct": 30.0,
        "pop_pct": 0.8,
    },
    {
        "id": "f3",
        "sym": "f₃",
        "bg": "BG₃",
        "label": "Urban",
        "fill_light": "#ffedd5",
        "fill_strong": "#ea580c",
        "text_dark": "#9a3412",
        "area_pct": 15.0,
        "pop_pct": 33.1,
    },
    {
        "id": "f4",
        "sym": "f₄",
        "bg": "BG₄",
        "label": "Dense Urban",
        "fill_light": "#fee2e2",
        "fill_strong": "#dc2626",
        "text_dark": "#991b1b",
        "area_pct": 5.0,
        "pop_pct": 66.1,
    },
]

# Shared 380 x 266 map geometry
MAP_W, MAP_H = 380, 266
BG_POLYGONS = {
    "f1": "0,0 230,0 210,145 0,163",
    "f2": "230,0 380,0 380,151 210,145",
    "f3": "0,163 210,145 252,266 0,266",
    "f4": "210,145 380,151 380,266 252,266",
}

FIRE_PATH_D = (
    "M 117,51 "
    "C 161,35 224,43 266,65 "
    "C 302,83 312,123 294,153 "
    "C 280,177 262,191 236,195 "
    "C 208,201 182,217 146,213 "
    "C 109,209 81,187 73,155 "
    "C 65,119 75,67 117,51 Z"
)


def build_area_weighted_svg() -> str:
    """Build a tightly cropped, minimal, layered vector SVG diagram."""
    pad_x = 18
    gap = 64
    p1_x = pad_x
    p2_x = p1_x + MAP_W + gap
    p3_x = p2_x + MAP_W + gap
    W = p3_x + MAP_W + pad_x  # 1304 px

    map_y = 92
    eq_y = map_y + MAP_H + 26
    legend_y = eq_y + 66
    H = legend_y + 18  # 468 px

    font_stack = "'Helvetica Neue', Helvetica, Arial, -apple-system, sans-serif"

    parts: list[str] = []
    parts.append(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <style>
      .title {{ font-family: {font_stack}; font-size: 20.5px; font-weight: 700; fill: {INK}; }}
      .step-num {{ font-family: {font_stack}; font-size: 12px; font-weight: 700; fill: #ffffff; }}
      .step-title {{ font-family: {font_stack}; font-size: 14.8px; font-weight: 700; fill: {INK}; }}
      .eq-main {{ font-family: {font_stack}; font-size: 14.5px; font-weight: 700; fill: {INK}; }}
      .eq-accent {{ font-family: {font_stack}; font-size: 14.5px; font-weight: 700; fill: {ACCENT_BLUE}; }}
      .caption {{ font-family: {font_stack}; font-size: 11.4px; font-weight: 400; fill: {MUTED}; }}
      .label-sm {{ font-family: {font_stack}; font-size: 11px; font-weight: 600; fill: {INK}; }}
      .label-xs {{ font-family: {font_stack}; font-size: 10.4px; font-weight: 400; fill: {MUTED}; }}
      .arrow-lbl {{ font-family: {font_stack}; font-size: 10.4px; font-weight: 600; fill: {MUTED}; }}
    </style>

    <clipPath id="clip-map-frame">
      <rect x="0" y="0" width="{MAP_W}" height="{MAP_H}" rx="6" ry="6"/>
    </clipPath>
    <clipPath id="clip-fire-perimeter">
      <path d="{FIRE_PATH_D}"/>
    </clipPath>

    <pattern id="fire-hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(35)">
      <line x1="0" y1="0" x2="0" y2="8" stroke="{FIRE_RED}" stroke-width="1.2" stroke-opacity="0.28"/>
    </pattern>

    <marker id="arrow-slate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{BORDER_DARK}"/>
    </marker>
  </defs>

  <!-- Clean White Canvas -->
  <rect x="0" y="0" width="{W}" height="{H}" fill="{BG_WHITE}"/>

  <!-- Header -->
  <g id="header">
    <text x="{p1_x}" y="31" class="title">Area-Weighted Spatial Interpolation of Burned-Area Population Density</text>
    <line x1="{p1_x}" y1="44" x2="{W - p1_x}" y2="44" stroke="{BORDER}" stroke-width="1"/>
  </g>
"""
    )

    # =========================================================================
    # PANEL 1: SPATIAL OVERLAY
    # =========================================================================
    parts.append(
        f"""
  <!-- =================================================================== -->
  <!-- STAGE 1: SPATIAL OVERLAY                                            -->
  <!-- =================================================================== -->
  <g id="stage-1-overlay">
    <circle cx="{p1_x + 12}" cy="69" r="11.5" fill="{INK}"/>
    <text x="{p1_x + 12}" y="73.5" text-anchor="middle" class="step-num">1</text>
    <text x="{p1_x + 31}" y="74" class="step-title">Spatial Overlay (EPSG:3310)</text>

    <g transform="translate({p1_x}, {map_y})">
      <g clip-path="url(#clip-map-frame)">
"""
    )
    for r in REGIMES:
        parts.append(
            f'        <polygon points="{BG_POLYGONS[r["id"]]}" fill="{r["fill_light"]}" stroke="{BORDER_DARK}" stroke-width="1.3"/>\n'
        )
    parts.append(
        f"""        <path d="{FIRE_PATH_D}" fill="{FIRE_RED}" fill-opacity="0.14"/>
        <path d="{FIRE_PATH_D}" fill="url(#fire-hatch)" stroke="{FIRE_STROKE}" stroke-width="2.5" stroke-dasharray="7,4"/>
      </g>
      <rect x="0" y="0" width="{MAP_W}" height="{MAP_H}" rx="6" fill="none" stroke="{BORDER}" stroke-width="1.2"/>

      <!-- Minimal clean corner labels (no boxes) -->
      <text x="14" y="26" font-family="{font_stack}" font-size="12" font-weight="700" fill="#155e75">BG₁ · Rural</text>
      <text x="14" y="42" font-family="{font_stack}" font-size="10.8" fill="#155e75">A₁, P₁ (ρ₁)</text>

      <text x="366" y="26" text-anchor="end" font-family="{font_stack}" font-size="12" font-weight="700" fill="#166534">BG₂ · Exurban</text>
      <text x="366" y="42" text-anchor="end" font-family="{font_stack}" font-size="10.8" fill="#166534">A₂, P₂ (ρ₂)</text>

      <text x="14" y="236" font-family="{font_stack}" font-size="12" font-weight="700" fill="#9a3412">BG₃ · Urban</text>
      <text x="14" y="252" font-family="{font_stack}" font-size="10.8" fill="#9a3412">A₃, P₃ (ρ₃)</text>

      <text x="366" y="236" text-anchor="end" font-family="{font_stack}" font-size="12" font-weight="700" fill="#991b1b">BG₄ · Dense Urban</text>
      <text x="366" y="252" text-anchor="end" font-family="{font_stack}" font-size="10.8" fill="#991b1b">A₄, P₄ (ρ₄)</text>

      <!-- Fire Perimeter Pill -->
      <rect x="132" y="114" width="116" height="24" rx="12" fill="#ffffff" fill-opacity="0.94" stroke="{FIRE_STROKE}" stroke-width="1.3"/>
      <text x="190" y="130" text-anchor="middle" font-family="{font_stack}" font-size="11.5" font-weight="700" fill="{FIRE_STROKE}">Fire Perimeter F</text>
    </g>

    <!-- Minimal equation / caption -->
    <text x="{p1_x + MAP_W/2}" y="{eq_y}" text-anchor="middle" class="eq-main">ρᵢ  =  Pᵢ / Aᵢ</text>
    <text x="{p1_x + MAP_W/2}" y="{eq_y + 22}" text-anchor="middle" class="caption">Temporally aligned Census block groups</text>
    <text x="{p1_x + MAP_W/2}" y="{eq_y + 38}" text-anchor="middle" class="caption">(land area Aᵢ, population Pᵢ) overlaid with fire F</text>
  </g>
"""
    )

    # =========================================================================
    # ARROW 1 -> 2
    # =========================================================================
    arr1_x0 = p1_x + MAP_W + 14
    arr1_x1 = p2_x - 14
    arr_y = map_y + MAP_H / 2
    parts.append(
        f"""
  <!-- Flow Arrow 1 -> 2 -->
  <g id="arrow-1-2">
    <line x1="{arr1_x0}" y1="{arr_y}" x2="{arr1_x1}" y2="{arr_y}" stroke="{BORDER_DARK}" stroke-width="2.4" marker-end="url(#arrow-slate)"/>
    <text x="{(arr1_x0 + arr1_x1)/2}" y="{arr_y - 12}" text-anchor="middle" class="arrow-lbl">Intersect</text>
  </g>
"""
    )

    # =========================================================================
    # PANEL 2: POLYGON INTERSECTION
    # =========================================================================
    parts.append(
        f"""
  <!-- =================================================================== -->
  <!-- STAGE 2: POLYGON INTERSECTION                                       -->
  <!-- =================================================================== -->
  <g id="stage-2-intersection">
    <circle cx="{p2_x + 12}" cy="69" r="11.5" fill="{INK}"/>
    <text x="{p2_x + 12}" y="73.5" text-anchor="middle" class="step-num">2</text>
    <text x="{p2_x + 31}" y="74" class="step-title">Polygon Intersection &amp; Apportionment</text>

    <g transform="translate({p2_x}, {map_y})">
      <g clip-path="url(#clip-map-frame)">
"""
    )
    for r in REGIMES:
        parts.append(
            f'        <polygon points="{BG_POLYGONS[r["id"]]}" fill="{SUBTLE_BG}" stroke="{BORDER}" stroke-width="1.1" stroke-dasharray="4,3"/>\n'
        )
    parts.append('        <g clip-path="url(#clip-fire-perimeter)">\n')
    for r in REGIMES:
        parts.append(
            f'          <polygon points="{BG_POLYGONS[r["id"]]}" fill="{r["fill_strong"]}" fill-opacity="0.80" stroke="#ffffff" stroke-width="2.4"/>\n'
        )
    parts.append(
        f"""        </g>
        <path d="{FIRE_PATH_D}" fill="none" stroke="{INK}" stroke-width="2.0"/>
      </g>
      <rect x="0" y="0" width="{MAP_W}" height="{MAP_H}" rx="6" fill="none" stroke="{BORDER}" stroke-width="1.2"/>

      <!-- Clean fragment badges inside each clipped polygon -->
      <circle cx="144" cy="103" r="14" fill="#ffffff" fill-opacity="0.94" stroke="#0891b2" stroke-width="1.5"/>
      <text x="144" y="107.5" text-anchor="middle" font-family="{font_stack}" font-size="12" font-weight="700" fill="#155e75">f₁</text>

      <circle cx="254" cy="107" r="14" fill="#ffffff" fill-opacity="0.94" stroke="#15803d" stroke-width="1.5"/>
      <text x="254" y="111.5" text-anchor="middle" font-family="{font_stack}" font-size="12" font-weight="700" fill="#166534">f₂</text>

      <circle cx="150" cy="183" r="14" fill="#ffffff" fill-opacity="0.94" stroke="#ea580c" stroke-width="1.5"/>
      <text x="150" y="187.5" text-anchor="middle" font-family="{font_stack}" font-size="12" font-weight="700" fill="#9a3412">f₃</text>

      <circle cx="244" cy="168" r="12.5" fill="#ffffff" fill-opacity="0.94" stroke="#dc2626" stroke-width="1.5"/>
      <text x="244" y="172" text-anchor="middle" font-family="{font_stack}" font-size="11.5" font-weight="700" fill="#991b1b">f₄</text>

      <!-- Lightweight area/pop margin callouts (no heavy boxes) -->
      <text x="14" y="25" font-family="{font_stack}" font-size="11" font-weight="700" fill="#155e75">f₁: a₁ → p₁</text>
      <line x1="78" y1="28" x2="133" y2="91" stroke="#0891b2" stroke-width="1.1"/>

      <text x="366" y="25" text-anchor="end" font-family="{font_stack}" font-size="11" font-weight="700" fill="#166534">f₂: a₂ → p₂</text>
      <line x1="302" y1="28" x2="262" y2="94" stroke="#15803d" stroke-width="1.1"/>

      <text x="14" y="249" font-family="{font_stack}" font-size="11" font-weight="700" fill="#9a3412">f₃: a₃ → p₃</text>
      <line x1="78" y1="242" x2="140" y2="195" stroke="#ea580c" stroke-width="1.1"/>

      <text x="366" y="249" text-anchor="end" font-family="{font_stack}" font-size="11" font-weight="700" fill="#991b1b">f₄: a₄ → p₄</text>
      <line x1="302" y1="242" x2="251" y2="180" stroke="#dc2626" stroke-width="1.1"/>
    </g>

    <!-- Clean formula directly underneath -->
    <text x="{p2_x + MAP_W/2}" y="{eq_y}" text-anchor="middle" class="eq-main">pᵢ  =  min( aᵢ / Aᵢ , 1 ) · Pᵢ   ≈   aᵢ · ρᵢ</text>
    <text x="{p2_x + MAP_W/2}" y="{eq_y + 22}" text-anchor="middle" class="caption">Clip fire F by each BGᵢ into fragments fᵢ of area aᵢ;</text>
    <text x="{p2_x + MAP_W/2}" y="{eq_y + 38}" text-anchor="middle" class="caption">apportion BG population by burned area fraction</text>
  </g>
"""
    )

    # =========================================================================
    # ARROW 2 -> 3
    # =========================================================================
    arr2_x0 = p2_x + MAP_W + 14
    arr2_x1 = p3_x - 14
    parts.append(
        f"""
  <!-- Flow Arrow 2 -> 3 -->
  <g id="arrow-2-3">
    <line x1="{arr2_x0}" y1="{arr_y}" x2="{arr2_x1}" y2="{arr_y}" stroke="{BORDER_DARK}" stroke-width="2.4" marker-end="url(#arrow-slate)"/>
    <text x="{(arr2_x0 + arr2_x1)/2}" y="{arr_y - 12}" text-anchor="middle" class="arrow-lbl">Aggregate</text>
  </g>
"""
    )

    # =========================================================================
    # PANEL 3: AREA-WEIGHTED RE-AGGREGATION
    # =========================================================================
    bar_x = 18
    bar_w = MAP_W - 36
    bar1_y = 58
    bar2_y = 172
    bar_h = 40

    parts.append(
        f"""
  <!-- =================================================================== -->
  <!-- STAGE 3: AREA-WEIGHTED RE-AGGREGATION                               -->
  <!-- =================================================================== -->
  <g id="stage-3-aggregation">
    <circle cx="{p3_x + 12}" cy="69" r="11.5" fill="{INK}"/>
    <text x="{p3_x + 12}" y="73.5" text-anchor="middle" class="step-num">3</text>
    <text x="{p3_x + 31}" y="74" class="step-title">Area-Weighted Re-Aggregation</text>

    <g transform="translate({p3_x}, {map_y})">
      <rect x="0" y="0" width="{MAP_W}" height="{MAP_H}" rx="6" fill="{SUBTLE_BG}" stroke="{BORDER}" stroke-width="1.2"/>

      <text x="{bar_x}" y="34" class="label-sm">Burned Area Share  (aᵢ / A<tspan baseline-shift="sub" font-size="78%">F</tspan>)</text>
"""
    )

    # Stacked Bar 1: Area Share
    cur_x = float(bar_x)
    area_edges: list[tuple[float, float]] = []
    for r in REGIMES:
        sw = bar_w * (r["area_pct"] / 100.0)
        area_edges.append((cur_x, cur_x + sw))
        parts.append(
            f'      <rect x="{cur_x:.1f}" y="{bar1_y}" width="{sw:.1f}" height="{bar_h}" fill="{r["fill_strong"]}" fill-opacity="0.85" stroke="#ffffff" stroke-width="1.4"/>\n'
        )
        if sw >= 42:
            parts.append(
                f'      <text x="{cur_x + sw/2:.1f}" y="{bar1_y + 24}" text-anchor="middle" font-family="{font_stack}" font-size="11" font-weight="700" fill="#ffffff">{r["sym"]} ({r["area_pct"]:.0f}%)</text>\n'
            )
        else:
            parts.append(
                f'      <text x="{cur_x + sw/2:.1f}" y="{bar1_y - 6}" text-anchor="middle" font-family="{font_stack}" font-size="9.8" font-weight="700" fill="{r["text_dark"]}">{r["sym"]} ({r["area_pct"]:.0f}%)</text>\n'
            )
        cur_x += sw

    # Population Share segment edges
    cur_x = float(bar_x)
    pop_edges: list[tuple[float, float]] = []
    for r in REGIMES:
        sw = max(bar_w * (r["pop_pct"] / 100.0), 3.0)
        pop_edges.append((cur_x, cur_x + sw))
        cur_x += sw
    pop_edges[-1] = (pop_edges[-1][0], bar_x + bar_w)

    # Subtle flow ribbons connecting f3 & f4 between Area Share and Pop Share
    for idx in (2, 3):
        r = REGIMES[idx]
        ax0, ax1 = area_edges[idx]
        px0, px1 = pop_edges[idx]
        y_top = bar1_y + bar_h
        y_bot = bar2_y
        ym = (y_top + y_bot) / 2.0
        parts.append(
            f'      <path d="M {ax0:.1f},{y_top} C {ax0:.1f},{ym:.1f} {px0:.1f},{ym:.1f} {px0:.1f},{y_bot} '
            f'L {px1:.1f},{y_bot} C {px1:.1f},{ym:.1f} {ax1:.1f},{ym:.1f} {ax1:.1f},{y_top} Z" '
            f'fill="{r["fill_strong"]}" fill-opacity="0.14"/>\n'
        )

    parts.append(
        f'      <text x="{bar_x}" y="{bar2_y - 10}" class="label-sm">Impacted Population Share  (pᵢ / P<tspan baseline-shift="sub" font-size="78%">F</tspan>)</text>\n'
    )

    for idx, r in enumerate(REGIMES):
        px0, px1 = pop_edges[idx]
        sw = px1 - px0
        parts.append(
            f'      <rect x="{px0:.1f}" y="{bar2_y}" width="{sw:.1f}" height="{bar_h}" fill="{r["fill_strong"]}" fill-opacity="0.88" stroke="#ffffff" stroke-width="1.4"/>\n'
        )
        if sw >= 54:
            parts.append(
                f'      <text x="{px0 + sw/2:.1f}" y="{bar2_y + 24}" text-anchor="middle" font-family="{font_stack}" font-size="11" font-weight="700" fill="#ffffff">{r["sym"]} ({r["pop_pct"]:.1f}%)</text>\n'
            )

    parts.append(
        f"""      <text x="{bar_x}" y="{bar2_y + bar_h + 18}" class="label-xs">f₁: &lt;0.1%  ·  f₂: 0.8%</text>
      <text x="{bar_x + bar_w}" y="{bar2_y + bar_h + 18}" text-anchor="end" font-family="{font_stack}" font-size="10.2" font-weight="600" fill="#991b1b">Dense Urban edge drives exposure</text>
    </g>

    <!-- Clean final aggregation equation -->
    <text x="{p3_x + MAP_W/2}" y="{eq_y}" text-anchor="middle" class="eq-accent">ρ̄<tspan baseline-shift="sub" font-size="76%">F</tspan>  =  ( Σ pᵢ ) / ( Σ aᵢ )  =  Σ ( aᵢ / A<tspan baseline-shift="sub" font-size="76%">F</tspan> ) · ρᵢ</text>
    <text x="{p3_x + MAP_W/2}" y="{eq_y + 22}" text-anchor="middle" class="caption">Total burned area A<tspan baseline-shift="sub" font-size="78%">F</tspan> = Σ aᵢ  ·  Total impacted pop P<tspan baseline-shift="sub" font-size="78%">F</tspan> = Σ pᵢ</text>
    <text x="{p3_x + MAP_W/2}" y="{eq_y + 38}" text-anchor="middle" class="caption">Conserves population mass across heterogeneous WUI perimeters</text>
  </g>

  <!-- Minimal Bottom Legend Strip -->
  <g id="legend" transform="translate({p1_x}, {legend_y})">
    <line x1="0" y1="-16" x2="{W - 2 * p1_x}" y2="-16" stroke="{BORDER}" stroke-width="0.9"/>
    <text x="0" y="3" class="label-sm">Density Regimes:</text>

    <rect x="108" y="-8" width="13" height="13" rx="2" fill="#0891b2" fill-opacity="0.84"/>
    <text x="126" y="3" class="label-xs">Rural (0.1–1/km²)</text>

    <rect x="234" y="-8" width="13" height="13" rx="2" fill="#16a34a" fill-opacity="0.84"/>
    <text x="252" y="3" class="label-xs">Exurban (1–10/km²)</text>

    <rect x="372" y="-8" width="13" height="13" rx="2" fill="#ea580c" fill-opacity="0.84"/>
    <text x="390" y="3" class="label-xs">Urban (100–1,000/km²)</text>

    <rect x="536" y="-8" width="13" height="13" rx="2" fill="#dc2626" fill-opacity="0.86"/>
    <text x="554" y="3" class="label-xs">Dense Urban (1,000+/km²)</text>

    <line x1="704" y1="-1.5" x2="730" y2="-1.5" stroke="{FIRE_STROKE}" stroke-width="2.5" stroke-dasharray="6,3"/>
    <text x="736" y="3" class="label-xs">Fire Perimeter F</text>

    <text x="{W - 2 * p1_x}" y="3" text-anchor="end" class="label-xs">Example: A<tspan baseline-shift="sub" font-size="78%">F</tspan> = 10 km², P<tspan baseline-shift="sub" font-size="78%">F</tspan> = 1,815, ρ̄<tspan baseline-shift="sub" font-size="78%">F</tspan> = 181.5/km²</text>
  </g>
</svg>
"""
    )

    return "".join(parts)


def render_area_weighted_svg(
    stem: str = "fig02_area_weighted_interpolation_methodology",
    png_width: int = 2608,
    output_dir: Path = DEFAULT_FIGURES_DIR,
) -> tuple[Path, Path]:
    """Write the tightly cropped conceptual SVG and matching high-res PNG."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_str = build_area_weighted_svg()
    svg_path = out_dir / f"{stem}.svg"
    svg_path.write_text(svg_str, encoding="utf-8")
    logger.info("Saved streamlined conceptual SVG diagram to %s", svg_path)

    png_path = out_dir / f"{stem}.png"
    rasterize_svg_to_png(svg_path, png_path, width=png_width)
    return svg_path, png_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    svg_p, png_p = render_area_weighted_svg()
    print(f"Rendered SVG: {svg_p}")
    if png_p:
        print(f"Rendered PNG: {png_p}")
