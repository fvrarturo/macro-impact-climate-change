"""
004_disaster_events_analysis.py

Initial diagnostics for EM-DAT disaster events. This script summarises the
constructed disaster panel (country-year counts) and produces a few figures to
understand trends and distribution across hazard types.

Outputs
-------
Tables (output/tables):
- 004_disaster_counts_by_year.csv
- 004_disaster_counts_by_type.csv
- 004_disaster_top_countries.csv
- 004_disaster_correlations.csv

Figures (output/figures/initial_work):
- 004_disaster_counts_timeseries.png
- 004_disaster_type_share.png
- 004_disaster_top_countries.png
- 004_disaster_correlation_heatmap.png
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CACHE_DIR = PROJECT_ROOT / "output" / "mplcache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import DATA_WORK, FIGURES, TABLES

sns.set_theme(style="whitegrid")
FIGURE_SUBDIR = FIGURES / "initial_work"
FIGURE_SUBDIR.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

DISASTER_FILE_CANDIDATES: List[Path] = [
    DATA_WORK / "disasters_country_year.parquet",
    DATA_WORK / "disasters_panel.parquet",
]


def load_disaster_panel() -> Tuple[pd.DataFrame, Path]:
    for path in DISASTER_FILE_CANDIDATES:
        if path.exists():
            df = pd.read_parquet(path)
            return df, path
    raise FileNotFoundError(
        "No disaster panel found. Expected one of: "
        + ", ".join(str(p.relative_to(PROJECT_ROOT)) for p in DISASTER_FILE_CANDIDATES)
    )


def prepare_panel(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "year" not in df.columns:
        raise ValueError("Disaster panel must contain a 'year' column")
    if "countrycode" not in df.columns:
        raise ValueError("Disaster panel must contain a 'countrycode' column")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    df = df.sort_values(["year", "countrycode"]).reset_index(drop=True)
    return df


def compute_counts_by_year(df: pd.DataFrame) -> pd.DataFrame:
    group = df.groupby("year", as_index=True)
    counts = group.sum()
    counts["countries_affected"] = group["countrycode"].nunique()
    return counts


def compute_type_summary(df: pd.DataFrame, type_cols: List[str]) -> pd.DataFrame:
    summary = df[type_cols].sum().sort_values(ascending=False)
    summary_df = summary.to_frame(name="total_events")
    summary_df["share"] = summary_df["total_events"] / summary_df["total_events"].sum()
    return summary_df


def compute_top_countries(df: pd.DataFrame, total_col: str = "n_disasters", top_n: int = 10) -> pd.DataFrame:
    totals = df.groupby("countrycode", as_index=False)[total_col].sum()
    totals = totals.sort_values(total_col, ascending=False).head(top_n)
    return totals


def compute_correlations(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    sub = df[cols].dropna(how="all")
    if sub.empty:
        return pd.DataFrame()
    return sub.corr(method="pearson", min_periods=10)


def plot_time_series(counts: pd.DataFrame, total_col: str, output_name: str) -> Path:
    fig, ax1 = plt.subplots(figsize=(11, 5))
    ax1.plot(counts.index, counts[total_col], color="tab:blue", linewidth=2, label="Total events")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Number of events")
    ax1.grid(alpha=0.3)

    if "countries_affected" in counts.columns:
        ax2 = ax1.twinx()
        ax2.plot(counts.index, counts["countries_affected"], color="tab:orange", linewidth=1.75, label="Countries affected")
        ax2.set_ylabel("Countries affected")
        ax2.legend(loc="upper right")
    ax1.legend(loc="upper left")

    fig.tight_layout()
    output_path = FIGURE_SUBDIR / output_name
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_type_share(summary_df: pd.DataFrame, output_name: str) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    summary_df = summary_df.sort_values("total_events", ascending=False)
    sns.barplot(x=summary_df.index, y="total_events", data=summary_df, ax=ax, color="tab:blue")
    ax.set_xlabel("Disaster type")
    ax.set_ylabel("Total events")
    ax.set_title("Total disasters by type")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    fig.tight_layout()
    output_path = FIGURE_SUBDIR / output_name
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_top_countries(df_top: pd.DataFrame, output_name: str) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x="n_disasters", y="countrycode", data=df_top, ax=ax, color="tab:red")
    ax.set_xlabel("Total disasters (1960-2022)")
    ax.set_ylabel("Country")
    ax.set_title("Top countries by total disasters")

    fig.tight_layout()
    output_path = FIGURE_SUBDIR / output_name
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_correlation_heatmap(corr: pd.DataFrame, output_name: str) -> Path:
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, ax=ax, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.3)
    ax.set_title("Correlation across disaster metrics")

    fig.tight_layout()
    output_path = FIGURE_SUBDIR / output_name
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> None:
    print("=" * 80)
    print("004 – DISASTER EVENTS ANALYSIS")
    print("=" * 80)

    df_raw, dataset_path = load_disaster_panel()
    print(f"Loaded disaster panel: {dataset_path.relative_to(PROJECT_ROOT)} (rows={len(df_raw)})")

    df = prepare_panel(df_raw)

    type_columns = [
        col
        for col in df.columns
        if col.startswith("n_") and col not in {"n_disasters"}
    ]
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()

    counts_by_year = compute_counts_by_year(df)
    counts_by_year.to_csv(TABLES / "004_disaster_counts_by_year.csv", float_format="%.4f")
    print("Saved counts by year")

    type_summary = compute_type_summary(df, type_columns)
    type_summary.to_csv(TABLES / "004_disaster_counts_by_type.csv", float_format="%.4f")
    print("Saved counts by type")

    top_countries = compute_top_countries(df)
    top_countries.to_csv(TABLES / "004_disaster_top_countries.csv", index=False)
    print("Saved top countries table")

    corr_matrix = compute_correlations(df, [col for col in numeric_columns if col != "year"])
    if not corr_matrix.empty:
        corr_matrix.to_csv(TABLES / "004_disaster_correlations.csv", float_format="%.4f")
        print("Saved correlation matrix")
    else:
        print("⚠ Correlation matrix empty (insufficient overlapping data)")

    ts_path = plot_time_series(counts_by_year, "n_disasters", "004_disaster_counts_timeseries.png")
    print(f"Time series plot → {ts_path}")

    type_path = plot_type_share(type_summary, "004_disaster_type_share.png")
    print(f"Type share plot → {type_path}")

    top_country_path = plot_top_countries(top_countries, "004_disaster_top_countries.png")
    print(f"Top countries plot → {top_country_path}")

    if not corr_matrix.empty:
        heatmap_path = plot_correlation_heatmap(corr_matrix, "004_disaster_correlation_heatmap.png")
        print(f"Correlation heatmap → {heatmap_path}")

    print("\nDisaster event diagnostics complete.")


if __name__ == "__main__":
    main()
