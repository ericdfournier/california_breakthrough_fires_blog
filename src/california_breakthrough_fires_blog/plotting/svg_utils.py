"""Cross-platform SVG-to-PNG rasterization using pure-Python resvg_py (with rsvg-convert fallback)."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


def rasterize_svg_to_png(svg_path: Path, png_path: Path, width: int = 2800) -> Path:
    """Render an SVG file to a high-resolution PNG without requiring system binaries."""
    try:
        import resvg_py

        png_bytes = resvg_py.svg_to_bytes(svg_path=str(svg_path), width=width)
        png_path.write_bytes(png_bytes)
        logger.info("Rasterized %s -> %s via resvg-py (%dpx wide)", svg_path.name, png_path.name, width)
        return png_path
    except Exception as exc:
        logger.debug("resvg-py rasterization unavailable (%s); trying rsvg-convert.", exc)

    rsvg_bin = shutil.which("rsvg-convert")
    if rsvg_bin:
        subprocess.run(
            [rsvg_bin, "-w", str(width), str(svg_path), "-o", str(png_path)],
            check=True,
        )
        logger.info("Rasterized %s -> %s via rsvg-convert (%dpx wide)", svg_path.name, png_path.name, width)
        return png_path

    raise RuntimeError(
        "Could not rasterize SVG to PNG: neither resvg-py nor rsvg-convert is available."
    )
