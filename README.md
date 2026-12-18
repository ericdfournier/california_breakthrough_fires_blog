# `california_breakthrough_fires_blog`

Minimal, self-contained reproduction package for **"California's Breakthrough Fire Era: Quantifying California's Recent Devastating Wildfires Through the Joint Lens of Burned Area, Population Density, and Structural Loss."**

This repository reproduces all **9 figures**, **statistical test tables**, **density-regime summaries**, and **headline metrics** cited in the report on any macOS, Linux, or Windows machine with Python 3.11+—with **zero database server** (no PostgreSQL/PostGIS), **zero GIS/C system libraries**, **zero API keys**, and **no internet access required**.

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/ericdfournier/california_breakthrough_fires_blog.git
cd california_breakthrough_fires_blog

# 2. Create a virtual environment and install (pure Python wheels, ~10s)
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install .

# 3. Reproduce all 9 figures, statistical tables, and metric verification (~20s)
breakthrough-fires reproduce --output-dir outputs/
```

Using [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv && source .venv/bin/activate
uv pip install .
breakthrough-fires reproduce --output-dir outputs/
```

---

## Command-Line Interface (`breakthrough-fires`)

```text
breakthrough-fires [reproduce | figures | tables | verify] [options]
```

| Command | Description |
| :--- | :--- |
| `breakthrough-fires reproduce` | End-to-end reproduction: verifies data checksums, renders Figures 1–9, exports all statistical CSVs and headline metrics JSON, and asserts numerical parity with the report. |
| `breakthrough-fires figures --only 1,3,6,9` | Renders all figures (default `--only all`) or a comma-separated subset of Figures 1–9. |
| `breakthrough-fires tables` | Exports size–density correlations, nonparametric rank tests, Section 5 density-regime table, anomaly scores, and `report_headline_metrics.json`. |
| `breakthrough-fires verify` | Validates SHA-256 checksums in `data/processed/data_manifest.json` and verifies all key published report numbers. |

Common options (accepted before or after any subcommand):
- `--output-dir PATH`: Root directory for `figures/` and `tables/` (default: `outputs/`).
- `--data-dir PATH`: Path to processed Parquet data directory (default: `data/processed/`).
- `-v, --verbose`: Enable debug logging.

---

## Report Figure & Table Mapping

| Report Element | Generated File | Description |
| :--- | :--- | :--- |
| **Figure 1** (Sec 2) | `outputs/figures/fig01_wildfire_burn_area_bubble_timeline_by_cause.png` | 1878–2025 California wildfire bubble timeline by ignition source (`N = 23,257` dated fires). |
| **Figure 2** (Sec 3) | `outputs/figures/fig02_area_weighted_interpolation_methodology.{png,svg}` | Area-weighted spatial interpolation methodology diagram. |
| **Figure 3** (Sec 3) | `outputs/figures/fig03_wildfire_burned_area_and_structures_drilldown_by_cause.png` | Progressive temporal drill-down: burned area (`1878–2025`), impacted population (`1990–2025`), and DINS structural losses (`2013–2025`). |
| **Figure 4** (Sec 4) | `outputs/figures/fig04_wildfire_size_density_correlation_by_cause.png` | Within-cause log–log size–density Pearson $r$ forest plot with 95% Fisher-$z$ CIs (`N = 9,622`). |
| **Figure 5** (Sec 5) | `outputs/figures/fig05_population_density_regime_rationale.{png,svg}` | Physical, morphological, building-code, and FHSZ rationale for the six 1-decade density regimes. |
| **Figure 6** (Sec 6A) | `outputs/figures/fig06_wildfire_event_exposure_pareto_front.png` | Joint size–density exposure Pareto frontier (`1990–2025`). |
| **Figure 7** (Sec 6B) | `outputs/figures/fig07_wildfire_frequency_envelope_expansion.png` | Wildfire frequency density-envelope expansion (`1990` baseline vs. `1990–2025` cumulative max). |
| **Figure 8** (Sec 6B) | `outputs/figures/fig08_wildfire_impacted_population_envelope_expansion.png` | Impacted-population density-envelope expansion (`1990` baseline vs. `1990–2025` cumulative max). |
| **Figure 9** (Sec 6C) | `outputs/figures/fig09_wildfire_mahalanobis_weighted_alpha067_diagnostics.png` | Consequence-weighted Mahalanobis anomaly diagnostics ($\alpha = 0.67$). |
| **Sec 4 Correlations** | `outputs/tables/cause_size_density_correlations.csv` | Within-cause Pearson $r$, Spearman $\rho$, Fisher-$z$ CIs, and Cochran's $Q$ omnibus test. |
| **Sec 4 Rank Tests** | `outputs/tables/cause_impacted_population_tests.csv` | Kruskal-Wallis, Mann-Whitney $U$, Vargha-Delaney $A_{12}$, and BH-FDR $q$-values by cause and era. |
| **Sec 5 Summary Table** | `outputs/tables/density_regime_summary.csv` | Fire count, burned area, impacted population, and structural-loss shares across the six density regimes. |
| **Sec 6C Anomalies** | `outputs/tables/fire_anomalies.csv` | Robust Mahalanobis, consequence-weighted ($\alpha = 0.67$), and out-of-sample 2D KDE novelty scores. |
| **Headline Audit** | `outputs/tables/report_headline_metrics.json` | Machine-readable audit of headline statistics cited throughout the report. |

---

## Bundled Frozen Data Snapshot (`data/processed/`, ~1.5 MB)

To guarantee exact reproducibility even as upstream state archives are updated, the repository bundles compact, lossless Zstd-compressed Parquet snapshots exported from the `EPSG:3310` PostGIS spatial overlay:

- `fire_perimeters_meta.parquet` (`743 KB`): All `23,334` CAL FIRE FRAP historical perimeters (`1878–2025`) with the 17 verified 2020–2025 cause backfills applied (geometries omitted).
- `fire2pop.parquet` (`764 KB`): All `9,636` `1990–2025` fire perimeters joined to vintage-matched U.S. Census block-group populations (`1990` STF1A through `2024` ACS 5-Year) and CAL FIRE DINS structure inspections (`2013–2025`, `91.44 m` / `300 ft` buffer).
- `unattributed_fires_2020_2025_inferred_causes.csv` (`14 KB`): Full 35-fire audit log documenting the 17 `Confirmed (Official)` / `High` cause backfills and primary public investigation sources (USFS, CPUC, ATF/DOJ, FOIA).
- `data_manifest.json`: Source dataset URLs, archive DINS denominators, row counts, and SHA-256 checksums verified automatically by `breakthrough-fires verify`.

---

## Verification & Testing

```bash
pip install -e ".[dev]"
pytest -v
```

---

## Licensing & Citation

- **Code** (`src/`, `tests/`): Licensed under the [MIT License](LICENSE).
- **Derived Data & Figures** (`data/processed/`, generated tables and figures): Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE-DATA). Underlying public-domain records originate from CAL FIRE FRAP, CAL FIRE DINS, and the U.S. Census Bureau.
- **Citation**: See [CITATION.cff](CITATION.cff).
