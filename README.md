# Macroeconomic Impact of Climate Change

A Python replication and extension of Bilal & Känzig (2024) "The Macroeconomic Impact of Climate Change" using local projections methods to analyze the relationship between climate shocks and macroeconomic outcomes.

## Overview

This project consists of two main components:

### Part 1: Replication of Bilal & Känzig (2024)

We first replicate the core empirical analysis from Bilal & Känzig (2024), which examines how **global temperature shocks** affect world GDP per capita. The replication includes:

- **Time-Series Analysis**: Estimates impulse response functions (IRFs) for world GDP per capita response to global temperature shocks using annual data (1960-2019)
- **Panel Data Analysis**: Country-level panel analysis with local projections examining heterogeneous responses across countries
- **Robustness Checks**: Multiple specifications including alternative shock constructions (HP filter, LP one-step), control variable variations, and different sample periods
- **Shock Construction**: Builds global temperature shocks using forecast error methods (h=2 baseline) from area-weighted global temperature series

### Part 2: Extension to Local Climate Analysis

Building on the replication, we extend the analysis to examine **country-level climate impacts** using local climate variables:

- **Local Climate Anomalies**: Analyzes country-specific temperature, precipitation, and potential evapotranspiration (PET) anomalies relative to local climatology baselines (1950-1980)
- **Extreme Event Indicators**: Constructs indicators for extreme climate events (heat waves, droughts, floods) based on local climate distributions
- **Disaster Event Analysis**: Examines the relationship between climate-related disasters (floods, storms, droughts, wildfires, etc.) and economic outcomes using EMDAT disaster database
- **Multivariate Local Projections**: Estimates IRFs for multiple local climate variables simultaneously to understand their joint impact on GDP
- **Global vs. Local Comparison**: Compares the explanatory power of aggregated local climate shocks versus global temperature shocks

## Key Features

- **Comprehensive Data Pipeline**: Processes monthly climate data to construct both global temperature series and country-level climate panels
- **Local Projections Framework**: Implements Jordà (2005) local projections with HAC standard errors and wild bootstrap inference
- **Feature Engineering**: Creates standardized climate anomalies, extreme event indicators, and disaster variables from raw climate and disaster data
- **Reproducible Analysis**: Complete replication code with modular structure for easy extension and modification

## Project Structure

```
├── src/                           # Main source code
│   ├── 00_data_pipeline.py          # Complete data processing pipeline
│   │
│   # Part 1: Bilal & Känzig Replication
│   ├── 01_build_temperatures.py     # Construct global temperature series
│   ├── 02_construct_shocks.py       # Build global temperature shock variables
│   ├── 03_time_series_lp.py         # Time-series local projections (global shocks)
│   ├── 04_panel_lp.py               # Panel local projections (global shocks)
│   ├── 05_robustness.py             # Robustness checks for replication
│   │
│   # Part 2: Local Climate Extension
│   ├── 20_feature_engineering_climate.py  # Create local climate anomalies & events
│   ├── 21_event_based_analysis.py          # Disaster event IRFs
│   ├── 25_local_climate_lp.py             # Local climate multivariate LP
│   ├── 26_global_vs_local_comparison.py   # Compare global vs aggregated local
│   ├── 27_diagnostics.py                  # Diagnostic tests and validation
│   │
│   # Supporting modules
│   ├── config.py                   # Configuration and paths
│   ├── data_loader.py              # Data loading utilities
│   ├── utils.py                    # Statistical utilities
│   └── main.py                     # Main execution script
│
├── data/                          # Original data files
│   ├── climate_country_monthly.parquet  # Monthly climate data
│   ├── emdat_disasters.xlsx            # EMDAT disaster database
│   ├── pwt110_data.xlsx               # Penn World Table v11.0
│   └── micc_data.dta                 # Original B&K data (for comparison)
│
├── data_work/                     # Processed datasets (parquet format)
│   ├── temperature_global.parquet      # Global temperature series
│   ├── shocks_global_temperature.parquet # Global temperature shocks
│   ├── local_climate_panel.parquet      # Country-level climate panel
│   ├── disasters_panel.parquet          # Disaster events panel
│   └── [irf_*.parquet]                  # Impulse response function results
│
├── output/                        # Results and figures
│   ├── figures/                   # Generated plots
│   │   ├── figure3_timeseries_irf_baseline.png  # B&K replication figures
│   │   ├── figure5_panel_irf_baseline.png
│   │   ├── local_climate_multivariate_irfs.png  # Extension figures
│   │   └── event_irfs_disasters.png
│   └── tables/                    # Summary statistics and results
│
└── requirements.txt               # Python dependencies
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

### Run Full Analysis Pipeline

Execute the complete data processing and analysis pipeline:
```bash
python src/00_data_pipeline.py
```

This will:
1. Process climate data and construct global temperature series
2. Build global temperature shocks
3. Create local climate panel with anomalies and events
4. Merge with economic data (PWT)

### Part 1: Bilal & Känzig Replication

Run the core replication analysis:
```bash
# Time-series local projections (global shocks)
python src/03_time_series_lp.py

# Panel local projections (global shocks)
python src/04_panel_lp.py

# Robustness checks
python src/05_robustness.py
```

### Part 2: Local Climate Extension

Run the extended local climate analysis:
```bash
# Create local climate features (anomalies, extreme events)
python src/20_feature_engineering_climate.py

# Local climate multivariate local projections
python src/25_local_climate_lp.py

# Disaster event analysis
python src/21_event_based_analysis.py

# Compare global vs aggregated local shocks
python src/26_global_vs_local_comparison.py

# Diagnostic tests
python src/27_diagnostics.py
```

### Run Individual Components

You can also run individual data processing steps:
```bash
# Build global temperature series
python src/01_build_temperatures.py

# Construct temperature shocks
python src/02_construct_shocks.py
```

## Data Sources

- **Climate Data**: Monthly temperature and precipitation data from climate datasets
- **Economic Data**: Penn World Table (PWT) version 11.0 for GDP and economic indicators
- **Disaster Data**: EMDAT database for climate-related disaster events

## Outputs

Results are saved to:

### Figures (`output/figures/`)
- **Replication Figures**: 
  - `figure3_timeseries_irf_baseline.png` - World GDP response to global temperature shock
  - `figure5_panel_irf_baseline.png` - Panel IRF (baseline specification)
  - `figure5_panel_irf_expanded.png` - Panel IRF (expanded controls)
- **Extension Figures**:
  - `local_climate_multivariate_irfs.png` - Multivariate local climate IRFs
  - `event_irfs_disasters.png` - Disaster event IRFs by type
  - `robustness_shock_variants.png` - Robustness to shock construction
- **Diagnostics**: Placebo tests, pretrends, Granger causality tests

### Tables (`output/tables/`)
- Summary statistics for climate and economic variables
- Correlation matrices (global temperature, local climate, disasters)
- IRF coefficient tables for all specifications
- Robustness test results

### Processed Data (`data_work/`)
- `temperature_global.parquet` - Global temperature time series
- `shocks_global_temperature.parquet` - Global temperature shocks
- `local_climate_panel.parquet` - Country-year panel with climate anomalies
- `disasters_panel.parquet` - Disaster events panel
- `irf_*.parquet` - Impulse response function results for all specifications

## Methodology

### Local Projections Framework

The analysis uses local projections (Jordà, 2005) to estimate impulse response functions. The general specification is:

```
y_{t+h} − y_{t−1} = α_h + θ_h * Shock_t + x'_t β_h + ε_{t+h}
```

Where:
- `y` is log GDP per capita
- `Shock_t` is the climate shock variable (global or local)
- `x` includes control variables (lags of GDP growth, recession indicators)
- `h = 0, ..., 10` is the forecast horizon

Inference uses HAC standard errors and wild bootstrap methods.

### Part 1: Global Temperature Shocks (Bilal & Känzig Replication)

**Shock Construction:**
- Global temperature shocks are constructed as forecast errors from an AR model
- Baseline uses h=2 horizon forecast errors: `T_shock_t = T_t - E[T_t | T_{t-1}, ..., T_{t-p}]`
- Temperature series uses area-weighted global average

**Specifications:**
- Time-series: World GDP per capita response to global temperature shock
- Panel: Country-level GDP response with country and year fixed effects
- Robustness: Alternative shock constructions (HP filter, LP one-step), control variations, sample splits

### Part 2: Local Climate Analysis (Extension)

**Local Climate Variables:**
- **Temperature Anomalies**: Country-specific temperature deviations from local climatology (1950-1980 baseline)
- **Precipitation Anomalies**: Country-specific precipitation deviations
- **PET Anomalies**: Potential evapotranspiration anomalies (drought indicator)
- **Extreme Events**: Indicators for extreme temperature/precipitation events (e.g., >2σ deviations)
- **Disaster Events**: Binary indicators for floods, storms, droughts, wildfires, etc. from EMDAT

**Multivariate Specification:**
```
y_{i,t+h} − y_{i,t−1} = α_{i,h} + Σ_j θ_{j,h} * Climate_{j,i,t} + x'_{i,t} β_h + ε_{i,t+h}
```

Where multiple local climate variables are included simultaneously to capture their joint impact.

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
