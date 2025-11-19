"""
Integrate PWT economic data with climate data for panel analysis

This module creates merged datasets ready for panel local projections.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from .config import DATA_WORK, MAIN_SAMPLE_START, MAIN_SAMPLE_END
from .load_pwt_data import load_pwt_data, prepare_pwt_for_panel
from .data_loader import save_processed_data
from .utils import forecast_error_shock


def load_climate_country_data(file_path=None):
    """
    Load country-level climate data.
    
    Parameters
    ----------
    file_path : str or Path, optional
        Path to climate parquet file. Defaults to data_work/climate_country_monthly.parquet
    
    Returns
    -------
    df_climate : DataFrame
        Climate data with columns: countrycode, year, month, tmp, tmn, pre
    """
    if file_path is None:
        file_path = DATA_WORK / "climate_country_monthly.parquet"
    
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(
            f"Climate data not found: {file_path}\n"
            f"Run aggregate_climate_data.py first to create country-level data."
        )
    
    print(f"Loading climate data from: {file_path}")
    df_climate = pd.read_parquet(file_path)
    
    print(f"  Shape: {df_climate.shape}")
    print(f"  Countries: {df_climate['countrycode'].nunique()}")
    print(f"  Time range: {df_climate['year'].min():.0f}-{df_climate['year'].max():.0f}")
    print(f"  Variables: {[c for c in df_climate.columns if c not in ['countrycode', 'year', 'month']]}")
    
    return df_climate


def aggregate_climate_to_annual(df_climate_monthly):
    """
    Aggregate monthly climate data to annual averages.
    
    Parameters
    ----------
    df_climate_monthly : DataFrame
        Monthly climate data
    
    Returns
    -------
    df_climate_annual : DataFrame
        Annual climate data
    """
    print("\nAggregating climate data from monthly to annual...")
    
    # Group by country and year, average monthly values
    climate_vars = [c for c in df_climate_monthly.columns 
                   if c not in ['countrycode', 'year', 'month']]
    
    df_annual = df_climate_monthly.groupby(['countrycode', 'year'])[climate_vars].mean().reset_index()
    
    print(f"  Annual shape: {df_annual.shape}")
    print(f"  Countries: {df_annual['countrycode'].nunique()}")
    print(f"  Years: {df_annual['year'].min():.0f}-{df_annual['year'].max():.0f}")
    
    return df_annual


def create_country_temperature_shocks(df_climate_annual, temp_var='tmp', h=2, p=2):
    """
    Create country-level temperature shocks using forecast error method.
    
    Parameters
    ----------
    df_climate_annual : DataFrame
        Annual climate data (countrycode, year, temp_var)
    temp_var : str
        Temperature variable name (e.g., 'tmp')
    h : int
        Forecast horizon for shock construction
    p : int
        Number of lags for forecasting
    
    Returns
    -------
    df_shocks : DataFrame
        Country-level temperature shocks (countrycode, year, shock variable)
    """
    print(f"\nCreating country-level temperature shocks (h={h}, p={p})...")
    
    df_shocks = []
    
    countries = df_climate_annual['countrycode'].unique()
    print(f"  Processing {len(countries)} countries...")
    
    for i, country in enumerate(countries):
        df_country = df_climate_annual[
            df_climate_annual['countrycode'] == country
        ].sort_values('year').reset_index(drop=True)
        
        if temp_var not in df_country.columns:
            continue
        
        temp_series = df_country[temp_var].values
        
        # Construct shock using forecast error
        shock = forecast_error_shock(temp_series, h=h, p=p)
        
        # Add to results
        df_country_shock = pd.DataFrame({
            'countrycode': country,
            'year': df_country['year'].values,
            f'{temp_var}_shock_h{h}': shock
        })
        
        df_shocks.append(df_country_shock)
        
        if (i + 1) % 50 == 0:
            print(f"    Processed {i+1}/{len(countries)} countries...")
    
    df_shocks = pd.concat(df_shocks, ignore_index=True)
    
    # Summary
    n_valid = df_shocks[f'{temp_var}_shock_h{h}'].notna().sum()
    print(f"\n✓ Created shocks for {len(countries)} countries")
    print(f"  Valid shock observations: {n_valid:,}")
    
    return df_shocks


def merge_pwt_climate(df_pwt, df_climate_annual, df_shocks=None):
    """
    Merge PWT economic data with climate data.
    
    Parameters
    ----------
    df_pwt : DataFrame
        PWT panel data (countrycode, year, economic variables)
    df_climate_annual : DataFrame
        Annual climate data (countrycode, year, climate variables)
    df_shocks : DataFrame, optional
        Country temperature shocks (countrycode, year, shock variables)
    
    Returns
    -------
    df_merged : DataFrame
        Merged panel dataset ready for analysis
    """
    print("\nMerging PWT and climate data...")
    
    # Start with PWT
    df_merged = df_pwt.copy()
    
    print(f"  PWT: {len(df_merged):,} observations, {df_merged['countrycode'].nunique()} countries")
    
    # Merge climate annual
    df_merged = df_merged.merge(
        df_climate_annual,
        on=['countrycode', 'year'],
        how='left'
    )
    
    print(f"  After climate merge: {len(df_merged):,} observations")
    
    # Merge shocks if provided
    if df_shocks is not None:
        df_merged = df_merged.merge(
            df_shocks,
            on=['countrycode', 'year'],
            how='left'
        )
        print(f"  After shocks merge: {len(df_merged):,} observations")
    
    # Filter to main sample
    df_merged = df_merged[
        (df_merged['year'] >= MAIN_SAMPLE_START) & 
        (df_merged['year'] <= MAIN_SAMPLE_END)
    ].copy()
    
    print(f"  After filtering to {MAIN_SAMPLE_START}-{MAIN_SAMPLE_END}: {len(df_merged):,} observations")
    
    # Summary
    print(f"\nMerged dataset summary:")
    print(f"  Countries: {df_merged['countrycode'].nunique()}")
    print(f"  Years: {df_merged['year'].min():.0f}-{df_merged['year'].max():.0f}")
    print(f"  Total observations: {len(df_merged):,}")
    
    # Check completeness
    if 'tmp' in df_merged.columns:
        climate_valid = df_merged['tmp'].notna().sum()
        print(f"  Valid climate observations: {climate_valid:,} ({climate_valid/len(df_merged)*100:.1f}%)")
    
    if 'lnrgdppc' in df_merged.columns:
        gdp_valid = df_merged['lnrgdppc'].notna().sum()
        print(f"  Valid GDP observations: {gdp_valid:,} ({gdp_valid/len(df_merged)*100:.1f}%)")
    
    return df_merged


def create_baseline_variables(df_merged, baseline_years=[1957, 1958, 1959]):
    """
    Create baseline temperature and income variables for heterogeneity analysis.
    
    Parameters
    ----------
    df_merged : DataFrame
        Merged panel data
    baseline_years : list
        Years to use for baseline averages
    
    Returns
    -------
    df_merged : DataFrame
        Data with baseline variables added
    """
    print(f"\nCreating baseline variables (average of {baseline_years})...")
    
    # Baseline temperature
    df_baseline = df_merged[
        df_merged['year'].isin(baseline_years)
    ].groupby('countrycode').agg({
        'tmp': 'mean',
        'lnrgdppc': 'mean'
    }).reset_index()
    
    df_baseline.columns = ['countrycode', 'tmp_baseline', 'rgdppc_baseline']
    df_baseline['lnrgdppc_baseline'] = np.log(df_baseline['rgdppc_baseline'])
    
    # Merge back
    df_merged = df_merged.merge(
        df_baseline[['countrycode', 'tmp_baseline', 'lnrgdppc_baseline', 'rgdppc_baseline']],
        on='countrycode',
        how='left'
    )
    
    print(f"  Created baseline variables for {len(df_baseline)} countries")
    
    return df_merged


def create_full_panel_dataset(pwt_file=None, climate_file=None, 
                              create_shocks=True, create_baselines=True):
    """
    Create complete panel dataset ready for analysis.
    
    This is the main function that orchestrates everything.
    
    Parameters
    ----------
    pwt_file : str or Path, optional
        Path to PWT file
    climate_file : str or Path, optional
        Path to climate monthly parquet file
    create_shocks : bool
        Whether to create country-level temperature shocks
    create_baselines : bool
        Whether to create baseline variables for heterogeneity
    
    Returns
    -------
    df_panel : DataFrame
        Complete panel dataset ready for analysis
    """
    print("="*60)
    print("CREATING FULL PANEL DATASET")
    print("="*60)
    
    # 1. Load PWT
    print("\n[1/5] Loading PWT data...")
    df_pwt = load_pwt_data(file_path=pwt_file)
    df_pwt = prepare_pwt_for_panel(df_pwt)
    
    # 2. Load climate data
    print("\n[2/5] Loading climate data...")
    df_climate_monthly = load_climate_country_data(climate_file)
    
    # 3. Aggregate to annual
    print("\n[3/5] Aggregating climate to annual...")
    df_climate_annual = aggregate_climate_to_annual(df_climate_monthly)
    
    # 4. Create country shocks (optional)
    df_shocks = None
    if create_shocks:
        print("\n[4/5] Creating country-level temperature shocks...")
        df_shocks = create_country_temperature_shocks(df_climate_annual, temp_var='tmp', h=2, p=2)
    
    # 5. Merge everything
    print("\n[5/5] Merging datasets...")
    df_panel = merge_pwt_climate(df_pwt, df_climate_annual, df_shocks)
    
    # 6. Create baseline variables (optional)
    if create_baselines:
        print("\n[6/6] Creating baseline variables...")
        df_panel = create_baseline_variables(df_panel)
    
    # Save
    output_path = DATA_WORK / "panel_pwt_climate.parquet"
    save_processed_data(df_panel, output_path.name, "Merged PWT + Climate panel data")
    
    print("\n" + "="*60)
    print("PANEL DATASET CREATED!")
    print("="*60)
    print(f"\nDataset saved to: {output_path}")
    print(f"Ready for panel local projections analysis!")
    
    return df_panel


if __name__ == "__main__":
    # Create full panel dataset
    df_panel = create_full_panel_dataset()
    print("\nSample of merged data:")
    print(df_panel[['countrycode', 'year', 'lnrgdppc', 'tmp', 'tmp_shock_h2']].head(20))

