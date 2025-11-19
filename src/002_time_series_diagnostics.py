"""
002_time_series_diagnostics.py

Basic time-series diagnostics (ACF/PACF and quick plots) for Bilal & Känzig
replication data. Complements 001_data_overview.py by focusing on temporal
properties of key variables such as global temperature shocks and GDP.

Usage
-----
python src/002_time_series_diagnostics.py

Outputs
-------
Figures saved to:
- output/figures/002_acf_<variable>.png
- output/figures/002_pacf_<variable>.png
- output/figures/002_timeseries_<variable>.png
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Iterable, Tuple

import pandas as pd

# Ensure project root on sys.path when executed as a script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Configure Matplotlib cache directories before importing pyplot
CACHE_DIR = PROJECT_ROOT / "output" / "mplcache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR))
os.environ.setdefault("FONTCONFIG_PATH", str(CACHE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from src.config import DATA_ORIGINAL, DATA_WORK, FIGURES  # noqa: E402

plt.style.use("seaborn-v0_8")


def _ensure_output_dirs() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)


def load_dataset() -> Tuple[pd.DataFrame, str]:
    """Load dataset for diagnostics, mirroring logic from 001 script."""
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
            return df, path.name

    raise FileNotFoundError("No dataset found for diagnostics.")


def select_series(df: pd.DataFrame) -> Dict[str, pd.Series]:
    """Return dictionary of series to analyze."""
    mapping = {
        "gtmp_bkly_aw": "Global Temperature (Berkeley Earth, area-weighted)",
        "gtmp_bkly_aw_dtfe2s": "Global Temperature Shock (FE, h=2)",
        "dlnrgdppc_world_pwt": "World GDP Growth (PWT)",
        "dlnrgdppc_world": "World GDP Growth (Alt)",
        "lnrgdppc_world_pwt": "World GDP Level (PWT)",
    }

    result = {}
    for col, description in mapping.items():
        if col in df.columns:
            series = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(series) > 10:  # ensure enough data for diagnostics
                result[col] = series
            else:
                print(f"⚠ Skipping {col} (insufficient data)")
        else:
            print(f"⚠ Column {col} not found; skipping")

    if not result:
        raise ValueError("No valid series found for diagnostics.")

    return result


def plot_time_series(series: pd.Series, label: str, description: str) -> Path:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(series.index, series.values, color="tab:blue", linewidth=2)
    ax.set_title(f"{description} — Time Series")
    ax.set_xlabel("Year")
    ax.set_ylabel(description)
    ax.grid(alpha=0.3)

    output_path = FIGURES / f"002_timeseries_{label}.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_acf_pacf(series: pd.Series, label: str, description: str) -> Tuple[Path, Path]:
    lags = min(24, len(series) // 4)

    fig_acf, ax_acf = plt.subplots(figsize=(8, 4))
    plot_acf(series, lags=lags, ax=ax_acf, title=f"ACF – {description}")
    acf_path = FIGURES / f"002_acf_{label}.png"
    fig_acf.tight_layout()
    fig_acf.savefig(acf_path, dpi=150)
    plt.close(fig_acf)

    fig_pacf, ax_pacf = plt.subplots(figsize=(8, 4))
    try:
        plot_pacf(series, lags=lags, ax=ax_pacf, title=f"PACF – {description}", method="ywm")
    except Exception as exc:  # fallback if preferred method fails
        print(f"  ⚠ PACF computation failed for {label} with 'ywm' ({exc}). Retrying with 'ywmle'.")
        ax_pacf.clear()
        plot_pacf(series, lags=lags, ax=ax_pacf, title=f"PACF – {description}", method="ywmle")
    pacf_path = FIGURES / f"002_pacf_{label}.png"
    fig_pacf.tight_layout()
    fig_pacf.savefig(pacf_path, dpi=150)
    plt.close(fig_pacf)

    return acf_path, pacf_path


def sanitize_label(name: str) -> str:
    return name.replace("/", "_").replace(" ", "_")


def main() -> None:
    _ensure_output_dirs()
    df, source = load_dataset()
    series_map = select_series(df)

    print("=" * 80)
    print("002 – TIME-SERIES DIAGNOSTICS")
    print("=" * 80)
    print(f"Data source: {source}")

    for name, series in series_map.items():
        label = sanitize_label(name)
        description = name if not series.name else name

        print(f"\nAnalyzing: {name} ({len(series)} obs)")
        ts_path = plot_time_series(series, label, description)
        acf_path, pacf_path = plot_acf_pacf(series, label, description)

        print(f"  Time series plot  → {ts_path}")
        print(f"  ACF plot          → {acf_path}")
        print(f"  PACF plot         → {pacf_path}")

    print("\nDiagnostics complete.")


if __name__ == "__main__":
    main()
