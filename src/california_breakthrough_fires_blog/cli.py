"""Command-line interface for reproducing 'California's Breakthrough Fire Era'."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from california_breakthrough_fires_blog.analysis.anomalies import run_anomaly_diagnostics
from california_breakthrough_fires_blog.analysis.cause_correlations import (
    run_size_density_correlation_plot,
)
from california_breakthrough_fires_blog.analysis.cause_population_exposure import (
    run_exposure_significance_diagnostics,
)
from california_breakthrough_fires_blog.analysis.report_metrics import (
    compute_report_headline_metrics,
)
from california_breakthrough_fires_blog.config import (
    DATA_DIR,
    DEFAULT_OUTPUT_DIR,
)
from california_breakthrough_fires_blog.io import verify_data_integrity
from california_breakthrough_fires_blog.plotting.area_weighted_diagram import (
    render_area_weighted_svg,
)
from california_breakthrough_fires_blog.plotting.cause_bubble_timeline import (
    render_cause_bubble_timeline,
)
from california_breakthrough_fires_blog.plotting.density_regime_diagram import (
    render_density_regime_svg,
)
from california_breakthrough_fires_blog.plotting.figures import (
    render_core_report_figures,
)

ALL_FIGURE_NUMS = (1, 2, 3, 4, 5, 6, 7, 8, 9)


def _parse_figure_selection(spec: str | None) -> set[int]:
    if not spec or spec.strip().lower() == "all":
        return set(ALL_FIGURE_NUMS)
    selected: set[int] = set()
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        num = int(token)
        if num not in ALL_FIGURE_NUMS:
            raise argparse.ArgumentTypeError(
                f"Invalid figure number {num}; choose from {ALL_FIGURE_NUMS}."
            )
        selected.add(num)
    return selected


def run_figures(
    data_dir: Path,
    figures_dir: Path,
    tables_dir: Path,
    only: set[int],
) -> dict[str, Any]:
    """Render any subset (or all) of Figures 1-9 referenced in the report."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Any] = {}

    if 1 in only:
        outputs["fig01"] = str(render_cause_bubble_timeline(data_dir=data_dir, output_dir=figures_dir))

    if 2 in only:
        svg_p, png_p = render_area_weighted_svg(output_dir=figures_dir)
        outputs["fig02"] = {"svg": str(svg_p), "png": str(png_p)}

    core_needed = only & {3, 6, 7, 8}
    if core_needed:
        outputs.update(
            render_core_report_figures(
                data_dir=data_dir,
                output_dir=figures_dir,
                only=core_needed,
            )
        )

    if 4 in only:
        res4 = run_size_density_correlation_plot(
            data_dir=data_dir,
            figures_dir=figures_dir,
            tables_dir=tables_dir,
        )
        outputs["fig04"] = res4["figure_png"]

    if 5 in only:
        svg_p, png_p = render_density_regime_svg(output_dir=figures_dir)
        outputs["fig05"] = {"svg": str(svg_p), "png": str(png_p)}

    if 9 in only:
        res9 = run_anomaly_diagnostics(
            data_dir=data_dir,
            figures_dir=figures_dir,
            tables_dir=tables_dir,
            density_weight=0.67,
        )
        outputs["fig09"] = res9["mahalanobis_diagnostic_png"]

    return outputs


def run_tables_and_stats(data_dir: Path, figures_dir: Path, tables_dir: Path) -> dict[str, Any]:
    """Compute all statistical tables and report headline metrics."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    corr = run_size_density_correlation_plot(
        data_dir=data_dir,
        figures_dir=figures_dir,
        tables_dir=tables_dir,
    )
    exposure = run_exposure_significance_diagnostics(
        data_dir=data_dir,
        tables_dir=tables_dir,
        figures_dir=figures_dir,
        render_figure=False,
    )
    metrics = compute_report_headline_metrics(data_dir=data_dir, tables_dir=tables_dir)
    return {
        "size_density_correlations_csv": corr["summary_csv"],
        "cause_impacted_population_tests_csv": exposure["summary_csv"],
        "density_regime_summary_csv": metrics["density_regimes"]["table_csv"],
        "report_headline_metrics_json": str(tables_dir / "report_headline_metrics.json"),
        "headline_metrics": metrics,
    }


def verify_reproduction(
    data_dir: Path,
    tables_dir: Path,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify bundled data checksums and assert key published report metrics."""
    integrity = verify_data_integrity(data_dir)
    if metrics is None:
        metrics = compute_report_headline_metrics(data_dir=data_dir, tables_dir=tables_dir)

    checks = [
        ("frap_total_perimeters", metrics["scope"]["frap_total_perimeters"], 23334),
        ("frap_dated_perimeters", metrics["scope"]["frap_dated_perimeters"], 23257),
        ("fire2pop_1990_2025_perimeters", metrics["scope"]["fire2pop_1990_2025_perimeters"], 9636),
        ("positive_density_perimeters", metrics["scope"]["positive_density_perimeters"], 9622),
        ("dins_matched_perimeters", metrics["scope"]["dins_matched_perimeters"], 312),
        ("dins_destroyed_capture_pct", metrics["scope"]["dins_destroyed_capture_pct"], 99.6),
        ("dins_damaged_capture_pct", metrics["scope"]["dins_damaged_capture_pct"], 97.6),
        ("burned_area_pct_2000_2025", metrics["timeline"]["burned_area_pct_2000_2025"], 50.0),
        ("structures_2020", metrics["decoupling"]["structures_2020"], 10594),
        ("structures_2025", metrics["decoupling"]["structures_2025"], 18501),
        ("pooled_pearson_r", metrics["correlations"]["pooled_pearson_r"], -0.142),
        ("omnibus_cochran_Q", metrics["correlations"]["omnibus_cochran_Q"], 46.90),
        ("n_unweighted_gt3sigma_2017_2025", metrics["anomalies"]["n_unweighted_gt3sigma_2017_2025"], 16),
    ]

    failures: list[str] = []
    for name, actual, expected in checks:
        if actual != expected:
            failures.append(f"{name}: expected {expected}, got {actual}")

    if failures:
        raise AssertionError("Report metric verification failed:\n  - " + "\n  - ".join(failures))

    return {
        "data_integrity": integrity["ok"],
        "metrics_verified": len(checks),
        "status": "PASSED",
    }


def _common_args_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--data-dir",
        type=Path,
        default=argparse.SUPPRESS,
        help="Path to bundled processed Parquet directory (default: data/processed).",
    )
    common.add_argument(
        "--output-dir",
        type=Path,
        default=argparse.SUPPRESS,
        help="Root output directory for generated figures/ and tables/ (default: outputs/).",
    )
    common.add_argument(
        "-v", "--verbose", action="store_true", default=argparse.SUPPRESS, help="Enable verbose debug logging."
    )
    return common


def build_parser() -> argparse.ArgumentParser:
    common = _common_args_parser()
    parser = argparse.ArgumentParser(
        prog="breakthrough-fires",
        description=(
            "Self-contained CLI to reproduce all 9 figures, statistical tests, and summary "
            "tables referenced in 'California's Breakthrough Fire Era'."
        ),
        parents=[common],
    )
    parser.set_defaults(data_dir=DATA_DIR, output_dir=DEFAULT_OUTPUT_DIR, verbose=False)

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "reproduce",
        parents=[common],
        help="End-to-end reproduction: render Figures 1-9, compute all statistical tables, and verify metrics.",
    )

    p_fig = sub.add_parser(
        "figures",
        parents=[common],
        help="Render all or a selected subset of Figures 1-9.",
    )
    p_fig.add_argument(
        "--only",
        type=str,
        default="all",
        help="Comma-separated figure numbers to render (e.g. '1,3,6,9') or 'all' (default).",
    )

    sub.add_parser(
        "tables",
        parents=[common],
        help="Compute all statistical test CSVs, the Section 5 density-regime table, and headline metrics JSON.",
    )

    sub.add_parser(
        "verify",
        parents=[common],
        help="Verify bundled data SHA-256 checksums and assert headline report metrics match published values.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    data_dir: Path = args.data_dir
    out_dir: Path = args.output_dir
    figures_dir = out_dir / "figures"
    tables_dir = out_dir / "tables"

    result: dict[str, Any] = {}
    if args.command == "reproduce":
        verify_data_integrity(data_dir)
        figs = run_figures(data_dir, figures_dir, tables_dir, set(ALL_FIGURE_NUMS))
        exposure = run_exposure_significance_diagnostics(
            data_dir=data_dir,
            tables_dir=tables_dir,
            figures_dir=figures_dir,
            render_figure=False,
        )
        metrics = compute_report_headline_metrics(data_dir=data_dir, tables_dir=tables_dir)
        verif = verify_reproduction(data_dir, tables_dir, metrics=metrics)
        result = {
            "figures": figs,
            "tables": {
                "size_density_correlations_csv": str(tables_dir / "cause_size_density_correlations.csv"),
                "cause_impacted_population_tests_csv": exposure["summary_csv"],
                "density_regime_summary_csv": metrics["density_regimes"]["table_csv"],
                "fire_anomalies_csv": str(tables_dir / "fire_anomalies.csv"),
                "report_headline_metrics_json": str(tables_dir / "report_headline_metrics.json"),
            },
            "verification": verif,
        }
    elif args.command == "figures":
        selected = _parse_figure_selection(args.only)
        result = run_figures(data_dir, figures_dir, tables_dir, selected)
    elif args.command == "tables":
        result = run_tables_and_stats(data_dir, figures_dir, tables_dir)
    elif args.command == "verify":
        result = verify_reproduction(data_dir, tables_dir)

    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
