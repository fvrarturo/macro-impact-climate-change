"""
003_climate_data_analysis.py

Baseline climate diagnostics for the Bilal & Känzig replication package.

This script focuses on global temperature series and available climate
variables, producing basic statistics, correlations, and simple plots that
help validate modelling assumptions (stationarity, persistence, etc.).

Outputs
-------
Tables:
- output/tables/003_global_climate_correlations.csv
- output/tables/003_local_climate_summary.csv (if local panel available)

Figures (saved under output/figures/initial_work/):
- 003_global_temperature_timeseries.png
- 003_global_temperature_acf.png
- 003_global_temperature_pacf.png
- 003_global_temperature_hist.png
- 003_global_climate_correlations.png
- 003_local_climate_correlations.png (if available)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Configure matplotlib cache before importing pyplot
CACHE_DIR = PROJECT_ROOT / "output" / "mplcache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from src.config import DATA_ORIGINAL, DATA_WORK, FIGURES, TABLES

sns.set_theme(style="whitegrid")

FIGURE_SUBDIR = FIGURES / "initial_work"
FIGURE_SUBDIR.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)


def load_global_climate() -> Tuple[pd.DataFrame, str]:
    """Load a dataset containing global temperature levels and shocks."""
    candidate_paths = [
        DATA_WORK / "temperature_global_with_shocks.parquet",
        DATA_ORIGINAL / "micc_data.dta",
        DATA_WORK / "temperature_global.parquet",
    ]

    for path in candidate_paths:
        if path.exists():
            if path.suffix == ".parquet":
                df = pd.read_parquet(path)
            elif path.suffix == ".dta":
                import pyreadstat

                df, _ = pyreadstat.read_dta(str(path))
            else:
                continue

            if "year" in df.columns:
                df = df.set_index("year")
            elif df.index.name != "year":
                df.index.name = "year"

            df = df.sort_index()
            # Restrict to numeric columns only
            df = df.apply(pd.to_numeric, errors="coerce")
            return df, path.name

    raise FileNotFoundError("No global climate dataset found. Please run the data pipeline first.")


def load_local_climate() -> Optional[pd.DataFrame]:
    """Load aggregated local climate data if available."""
    candidate_paths = [
        DATA_WORK / "climate_country_annual.parquet",
        DATA_WORK / "climatology_country.parquet",
        DATA_WORK / "local_climate_panel.parquet",
    ]
    for path in candidate_paths:
        if path.exists():
            df = pd.read_parquet(path)
            if "year" in df.columns:
                df = df[df["year"].notna()]
            return df
    return None


def select_global_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Pick the most relevant global climate columns."""
    preferred_cols = [
        "gtmp_bkly_aw",
        "gtmp_noaa_aw",
        "gtmp_area_weighted",
        "gtmp_pop_weighted",
        "gtmp_bkly_aw_dtfe2s",
        "gtmp_bkly_aw_dtfe1s",
        "gtmp_noaa_aw_dtfe2s",
        "gtmp_noaa_aw_dtfe1s",
    ]
    available = [col for col in preferred_cols if col in df.columns]
    if not available:
        raise ValueError("Global dataset does not contain recognised temperature/shock columns.")

    numeric_df = df[available].apply(pd.to_numeric, errors="coerce").dropna(how="all")
    return numeric_df


def compute_correlations(df: pd.DataFrame, min_periods: int = 10) -> pd.DataFrame:
    corr = df.corr(method="pearson", min_periods=min_periods)
    return corr


def plot_global_temperature(series_map: Dict[str, pd.Series]) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5))
    for name, series in series_map.items():
        ax.plot(series.index, series.values, label=name.replace("_", " "), linewidth=2)
    ax.set_title("Global Temperature Series")
    ax.set_xlabel("Year")
    ax.set_ylabel("Temperature (°C or anomaly)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)

    output_path = FIGURE_SUBDIR / "003_global_temperature_timeseries.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_acf_pacf(series: pd.Series, label: str) -> Tuple[Path, Path]:
    lags = min(24, len(series) // 4)

    fig_acf, ax_acf = plt.subplots(figsize=(8, 4))
    plot_acf(series, lags=lags, ax=ax_acf, title=f"ACF – {label}")
    acf_path = FIGURE_SUBDIR / f"003_global_temperature_acf_{label}.png"
    fig_acf.tight_layout()
    fig_acf.savefig(acf_path, dpi=150)
    plt.close(fig_acf)

    fig_pacf, ax_pacf = plt.subplots(figsize=(8, 4))
    try:
        plot_pacf(series, lags=lags, ax=ax_pacf, title=f"PACF – {label}", method="ywm")
    except Exception as exc:
        print(f"⚠ PACF computation failed for {label} with 'ywm' ({exc}). Retrying with 'ywmle'.")
        ax_pacf.clear()
        plot_pacf(series, lags=lags, ax=ax_pacf, title=f"PACF – {label}", method="ywmle")
    pacf_path = FIGURE_SUBDIR / f"003_global_temperature_pacf_{label}.png"
    fig_pacf.tight_layout()
    fig_pacf.savefig(pacf_path, dpi=150)
    plt.close(fig_pacf)

    return acf_path, pacf_path


def plot_hist(series: pd.Series, label: str) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(series.dropna(), ax=ax, kde=True, color="tab:blue")
    ax.set_title(f"Distribution of {label}")
    ax.set_xlabel(label)
    ax.set_ylabel("Frequency")

    output_path = FIGURE_SUBDIR / f"003_global_temperature_hist_{label}.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_correlation_heatmap(corr: pd.DataFrame, filename: str, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, ax=ax, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    ax.set_title(title)

    output_path = FIGURE_SUBDIR / filename
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def summarize_local_climate(
    df_local: pd.DataFrame,
    min_obs: int = 30,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute summaries for local climate data using generic numeric columns.

    Returns
    -------
    summary_level : DataFrame
        Overall descriptive statistics (across all country-year observations).
    yearly_means : DataFrame
        Country-aggregated annual means for each variable (used for plotting).
    corr_yearly : DataFrame
        Correlation matrix computed on yearly global averages.
    """

    df_numeric = df_local.select_dtypes(include=[np.number]).copy()

    if df_numeric.empty:
        raise ValueError("Local climate dataset does not contain numeric columns.")

    # Drop identifier-like columns before computing overall stats
    drop_cols = {"year", "countrycode", "country_id", "iso3c", "lat", "lon"}
    columns_to_use = [col for col in df_numeric.columns if col not in drop_cols]
    if not columns_to_use:
        raise ValueError("No suitable numeric columns available for local climate analysis.")

    df_numeric = df_numeric[columns_to_use]

    # Overall descriptive statistics
    summary_level = df_numeric.describe().T

    # Aggregate by year (mean across countries) to inspect co-movement
    if "year" in df_local.columns:
        yearly_means = df_local[["year"] + columns_to_use].groupby("year", as_index=True).mean()
    else:
        yearly_means = df_numeric

    # Drop columns with insufficient data for correlations
    valid_cols = [col for col in yearly_means.columns if yearly_means[col].notna().sum() >= min_obs]
    yearly_means = yearly_means[valid_cols]

    corr_yearly = compute_correlations(yearly_means, min_periods=min_obs)

    return summary_level, yearly_means, corr_yearly


def main() -> None:
    print("=" * 80)
    print("003 – CLIMATE DATA ANALYSIS")
    print("=" * 80)

    global_df_raw, source = load_global_climate()
    print(f"Global climate dataset: {source} (rows={len(global_df_raw)})")

    global_df = select_global_columns(global_df_raw)
    global_corr = compute_correlations(global_df)
    global_corr_path = TABLES / "003_global_climate_correlations.csv"
    global_corr.to_csv(global_corr_path, float_format="%.4f")
    print(f"Saved global climate correlation matrix → {global_corr_path}")

    # Prepare series dictionary for plotting
    key_series = {}
    for col in ["gtmp_bkly_aw", "gtmp_noaa_aw", "gtmp_area_weighted", "gtmp_pop_weighted"]:
        if col in global_df.columns:
            series = global_df[col].dropna()
            if len(series) > 10:
                key_series[col] = series

    if not key_series:
        # fallback: use any column with sufficient data
        fallback_col = global_df.columns[0]
        key_series[fallback_col] = global_df[fallback_col].dropna()

    ts_path = plot_global_temperature(key_series)
    print(f"Saved global temperature timeseries plot → {ts_path}")

    # Use the first series for ACF/PACF/hist diagnostics
    first_label, first_series = next(iter(key_series.items()))
    acf_path, pacf_path = plot_acf_pacf(first_series, first_label)
    hist_path = plot_hist(first_series, first_label)
    print(f"  ACF plot → {acf_path}")
    print(f"  PACF plot → {pacf_path}")
    print(f"  Histogram → {hist_path}")

    heatmap_path = plot_correlation_heatmap(global_corr, "003_global_climate_correlations.png", "Global Climate Correlations")
    print(f"Saved global climate correlation heatmap → {heatmap_path}")

    # Local climate diagnostics
    df_local = load_local_climate()
    if df_local is not None:
        try:
            local_summary, yearly_means, local_corr = summarize_local_climate(df_local)
            local_summary_path = TABLES / "003_local_climate_summary.csv"
            local_yearly_path = TABLES / "003_local_climate_yearly_means.csv"
            local_corr_path = TABLES / "003_local_climate_correlations.csv"
            local_summary.to_csv(local_summary_path, float_format="%.4f")
            yearly_means.to_csv(local_yearly_path, float_format="%.4f")
            local_corr.to_csv(local_corr_path, float_format="%.4f")

            print(f"Saved local climate summary statistics → {local_summary_path}")
            print(f"Saved local climate yearly means → {local_yearly_path}")
            print(f"Saved local climate correlations → {local_corr_path}")

            if not local_corr.empty:
                heatmap_local_path = plot_correlation_heatmap(
                    local_corr,
                    "003_local_climate_correlations.png",
                    "Local Climate Variable Correlations",
                )
                print(f"Saved local climate correlation heatmap → {heatmap_local_path}")
            else:
                print("⚠ Local climate correlation matrix empty (insufficient overlapping data).")
        except ValueError as exc:
            print(f"⚠ Local climate analysis skipped: {exc}")
    else:
        print("⚠ No local climate dataset found – skipping local diagnostics.")

    print("\nClimate diagnostics complete. Review outputs in output/tables and output/figures/initial_work.")


if __name__ == "__main__":
    main()
