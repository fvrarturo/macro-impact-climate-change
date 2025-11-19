# Macroeconomic Impact of Climate Change

A Python replication of Bilal & Känzig (2024) "The Macroeconomic Impact of Climate Change" using local projections methods to analyze the relationship between global temperature shocks and macroeconomic outcomes.

## Overview

This project replicates the empirical analysis from Bilal & Känzig (2024), which examines how global temperature shocks affect world GDP per capita. The analysis uses local projections (LP) methods to estimate impulse response functions (IRFs) for both time-series and panel data specifications.

## Key Features

- **Time-Series Analysis**: Estimates IRFs for world GDP per capita response to global temperature shocks using annual data (1960-2019)
- **Panel Data Analysis**: Country-level panel analysis with local projections
- **Robustness Checks**: Multiple specifications including alternative shock constructions, control variables, and sample periods
- **Climate Data Processing**: Processes monthly climate data to construct global temperature series and shocks
- **Disaster Event Analysis**: Analyzes the relationship between climate disasters and economic outcomes

## Project Structure

```
├── src/                    # Main source code
│   ├── 00_data_pipeline.py    # Complete data processing pipeline
│   ├── 01_build_temperatures.py  # Construct global temperature series
│   ├── 02_construct_shocks.py    # Build temperature shock variables
│   ├── 03_time_series_lp.py      # Time-series local projections
│   ├── 04_panel_lp.py            # Panel local projections
│   ├── 05_robustness.py          # Robustness checks
│   └── main.py                   # Main execution script
├── data/                   # Original data files
├── data_work/             # Processed datasets (parquet format)
├── output/                 # Results and figures
│   ├── figures/           # Generated plots
│   └── tables/            # Summary statistics and results
└── requirements.txt       # Python dependencies
```

## Installation

1. Clone the repository:
```bash
git clone git@github.com:fvrarturo/macro-impact-climate-change.git
cd macro-impact-climate-change
```

2. Create a virtual environment and install dependencies:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### Run Full Replication

Execute the complete replication pipeline:
```bash
python src/main.py
```

### Run Data Pipeline Only

Process all datasets:
```bash
python src/00_data_pipeline.py
```

### Individual Analysis Modules

Run specific analysis components:
```bash
# Time-series local projections
python src/03_time_series_lp.py

# Panel local projections
python src/04_panel_lp.py

# Robustness checks
python src/05_robustness.py
```

## Data Sources

- **Climate Data**: Monthly temperature and precipitation data from climate datasets
- **Economic Data**: Penn World Table (PWT) version 11.0 for GDP and economic indicators
- **Disaster Data**: EMDAT database for climate-related disaster events

## Outputs

Results are saved to:
- `output/figures/` - Impulse response function plots and diagnostic figures
- `output/tables/` - Summary statistics, correlation matrices, and regression results
- `data_work/` - Processed datasets in parquet format

## Methodology

The analysis uses local projections (Jordà, 2005) to estimate impulse response functions:

**Time-Series Specification:**
```
y_{t+h} − y_{t−1} = α_h + θ_h * T_shock_t + x'_t β_h + ε_{t+h}
```

Where:
- `y` is log GDP per capita
- `T_shock` is the global temperature shock
- `x` includes control variables (lags of GDP growth, recession indicators)
- `h = 0, ..., 10` is the forecast horizon

Inference uses HAC standard errors and wild bootstrap methods.

## Requirements

See `requirements.txt` for full list. Key dependencies:
- pandas >= 2.0.0
- numpy >= 1.24.0
- statsmodels >= 0.14.0
- matplotlib >= 3.7.0
- xarray >= 2023.0.0 (for climate data)

## Citation

If you use this code, please cite:
> Bilal, A., & Känzig, D. R. (2024). The Macroeconomic Impact of Climate Change. *Journal of Political Economy*.
