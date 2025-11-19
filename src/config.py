"""
Configuration file for replication of Bilal & Känzig (2024)
"""
import os
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).parent.parent

# Data paths
DATA_RAW = PROJECT_ROOT / "data_raw"
DATA_WORK = PROJECT_ROOT / "data_work"
DATA_ORIGINAL = PROJECT_ROOT / "data"
OUTPUT = PROJECT_ROOT / "output"
FIGURES = OUTPUT / "figures"
TABLES = OUTPUT / "tables"

# Create directories if they don't exist
for path in [DATA_RAW, DATA_WORK, OUTPUT, FIGURES, TABLES]:
    path.mkdir(parents=True, exist_ok=True)

# Analysis settings
MAIN_SAMPLE_START = 1960
MAIN_SAMPLE_END = 2019
HORIZON_MAX = 10
SHOCK_LAGS = 2  # p = 2
GDP_LAGS = 2  # p = 2
SHOCK_HORIZON = 2  # h = 2 (baseline forecast error horizon)

# Confidence intervals
CI_68 = 0.32  # 1 - 0.68
CI_90 = 0.10  # 1 - 0.90

# Random seed for reproducibility
RANDOM_SEED = 12345

# Climatology baseline for temperature series
CLIMATOLOGY_START = 1951
CLIMATOLOGY_END = 1980

# Colors for plots (matching Stata style from .do file)
COLORS = {
    'blue': (0, 114, 189),
    'red': (217, 83, 25),
    'orange': (237, 177, 32),
    'dark_red': (162, 20, 47),
    'purple': (126, 47, 142),
    'green': (119, 172, 48)
}

# Convert RGB to matplotlib format (0-1 range)
COLORS_MATPLOTLIB = {k: tuple(c/255.0 for c in v) for k, v in COLORS.items()}

