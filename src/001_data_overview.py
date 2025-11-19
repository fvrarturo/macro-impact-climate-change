"""
001_data_overview.py

Initial exploratory analysis script for Bilal & Känzig replication data.

This script loads the primary time-series data, computes basic descriptive
statistics, correlation matrices, and generates a quick narrative summary.
It is designed to be run early in the workflow to sanity-check the data
used in subsequent replication steps.

Usage
-----
python src/001_data_overview.py

Outputs
-------
- output/tables/001_summary_statistics.csv
- output/tables/001_correlation_matrix.csv
- output/tables/001_selected_statistics.txt
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

# Ensure project root is on sys.path so we can import src modules when run as a script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_ORIGINAL, DATA_WORK, OUTPUT, TABLES  # noqa: E402


def _ensure_output_dirs() -> None:
    """Create output directories if they do not exist."""
    TABLES.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "logs").mkdir(parents=True, exist_ok=True)


def load_primary_dataset() -> Tuple[pd.DataFrame, str]:
    """Load the main macro/climate time-series dataset.

    Returns
    -------
    df : pandas.DataFrame
        DataFrame indexed by year containing the key variables.
    source : str
        Description of the data source used.
    """

    candidate_paths = [
        DATA_WORK / "timeseries_world.parquet",
        DATA_WORK / "temperature_global_with_shocks.parquet",
        DATA_ORIGINAL / "micc_data.dta",
        DATA_WORK / "temperature_global.parquet",
    ]

    for path in candidate_paths:
        if path.exists():
            if path.suffix == ".parquet":
                df = pd.read_parquet(path)
                source = f"{path.name}"
            elif path.suffix == ".dta":
                import pyreadstat  # local import to avoid dependency if unused

                df, _ = pyreadstat.read_dta(str(path))
                source = f"{path.name}"
            else:
                continue

            if "year" in df.columns:
                df = df.set_index("year")
            elif df.index.name != "year":
                df.index.name = "year"

            df = df.sort_index()
            return df, source

    raise FileNotFoundError(
        "No suitable dataset found. Checked: "
        + ", ".join(str(p.relative_to(PROJECT_ROOT)) for p in candidate_paths)
    )


def select_analysis_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Select and clean the columns most relevant for baseline diagnostics."""
    preferred_cols = [
        "gtmp_bkly_aw",
        "gtmp_noaa_aw",
        "gtmp_bkly_aw_dtfe2s",
        "gtmp_bkly_aw_dtfe1s",
        "lnrgdppc_world_pwt",
        "dlnrgdppc_world_pwt",
        "lnrgdppc_world",
        "dlnrgdppc_world",
        "recessiondates",
        "treasury1y",
        "lnpoil_wti",
    ]

    available_cols = [col for col in preferred_cols if col in df.columns]
    numeric_df = df[available_cols].apply(pd.to_numeric, errors="coerce")

    # Drop columns that are entirely missing
    numeric_df = numeric_df.dropna(axis=1, how="all")

    return numeric_df


def compute_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics for provided DataFrame."""
    summary = df.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).T
    summary = summary.rename(
        columns={
            "50%": "median",
            "std": "std_dev",
            "min": "min",
            "max": "max",
            "mean": "mean",
        }
    )
    return summary


def compute_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlations among numeric columns."""
    corr = df.corr(method="pearson", min_periods=10)
    return corr


def write_outputs(
    summary: pd.DataFrame,
    correlations: pd.DataFrame,
    df: pd.DataFrame,
    source: str,
) -> Path:
    """Persist outputs to disk and return the summary log path."""
    _ensure_output_dirs()

    summary_path = TABLES / "001_summary_statistics.csv"
    corr_path = TABLES / "001_correlation_matrix.csv"
    log_path = TABLES / "001_selected_statistics.txt"

    summary.to_csv(summary_path, float_format="%.6f")
    correlations.to_csv(corr_path, float_format="%.6f")

    top_n = df.tail(10)
    with log_path.open("w") as fh:
        fh.write("Basic Data Overview\n")
        fh.write("=" * 60 + "\n\n")
        fh.write(f"Data source: {source}\n")
        fh.write(f"Observations: {len(df)}\n")
        fh.write(f"Years covered: {df.index.min()} - {df.index.max()}\n")
        fh.write(f"Variables analyzed: {', '.join(df.columns)}\n\n")
        fh.write("Recent observations (last 10 rows):\n")
        fh.write(top_n.to_string(float_format=lambda x: f"{x:,.4f}") + "\n")

    return log_path


def print_console_summary(summary: pd.DataFrame, correlations: pd.DataFrame, source: str) -> None:
    """Print a concise summary to stdout for quick diagnostics."""
    print("=" * 80)
    print("001 – DATA OVERVIEW AND CORRELATIONS")
    print("=" * 80)
    print(f"Data source: {source}")
    print("\nSummary statistics (selected variables):")
    print(summary[["mean", "median", "std_dev", "min", "max"]].round(4))

    print("\nCorrelation matrix (top-left 5x5 block):")
    top_vars = correlations.columns[:5]
    print(correlations.loc[top_vars, top_vars].round(3))


def main() -> None:
    df_raw, source = load_primary_dataset()
    df_analysis = select_analysis_columns(df_raw)

    if df_analysis.empty:
        raise ValueError(
            "No numeric columns available for analysis. Verify the dataset contains "
            "the expected variables."
        )

    summary = compute_summary_statistics(df_analysis)
    correlations = compute_correlations(df_analysis)

    log_path = write_outputs(summary, correlations, df_analysis, source)
    print_console_summary(summary, correlations, source)

    print("\nOutputs saved to:")
    print(f"  - Summary stats: {TABLES / '001_summary_statistics.csv'}")
    print(f"  - Correlations: {TABLES / '001_correlation_matrix.csv'}")
    print(f"  - Narrative log: {log_path}")


if __name__ == "__main__":
    main()
