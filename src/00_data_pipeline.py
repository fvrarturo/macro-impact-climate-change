"""
Comprehensive Data Pipeline
Bilal & Känzig (2024)

This module orchestrates the entire data processing pipeline:
1. Load climate data (monthly country-level)
2. Load PWT economic data
3. Aggregate climate to annual
4. Create global temperature series
5. Construct temperature shocks
6. Merge all data for analysis
"""
import pandas as pd
import numpy as np
from pathlib import Path
from .config import DATA_ORIGINAL, DATA_WORK, MAIN_SAMPLE_START, MAIN_SAMPLE_END
from .data_loader import save_processed_data
from .load_pwt_data import load_pwt_data, prepare_pwt_for_panel
# Import with fallback for numbered modules
try:
    from .integrate_data import (
        load_climate_country_data, aggregate_climate_to_annual,
        merge_pwt_climate, create_baseline_variables,
        create_country_temperature_shocks
    )
except ImportError:
    import importlib
    integrate = importlib.import_module('src.integrate_data')
    load_climate_country_data = integrate.load_climate_country_data
    aggregate_climate_to_annual = integrate.aggregate_climate_to_annual
    merge_pwt_climate = integrate.merge_pwt_climate
    create_baseline_variables = integrate.create_baseline_variables
    create_country_temperature_shocks = integrate.create_country_temperature_shocks
# Import modules with numeric prefixes using importlib
import importlib
build_temp = importlib.import_module('src.01_build_temperatures')
main_build_temperatures = build_temp.main_build_temperatures

construct_shocks = importlib.import_module('src.02_construct_shocks')
construct_all_shock_variants = construct_shocks.construct_all_shock_variants


def create_complete_dataset():
    """
    Create complete dataset ready for replication analysis.
    
    This function:
    1. Processes climate data (monthly -> annual -> global)
    2. Processes PWT data
    3. Constructs global temperature shocks
    4. Creates panel dataset
    5. Creates baseline variables for heterogeneity
    """
    print("="*80)
    print("COMPREHENSIVE DATA PIPELINE")
    print("Bilal & Känzig (2024) Replication")
    print("="*80)
    
    # ============================================================
    # STEP 1: Build Temperature Series
    # ============================================================
    print("\n" + "="*80)
    print("STEP 1: BUILDING TEMPERATURE SERIES")
    print("="*80)
    
    temp_results = main_build_temperatures()
    df_climate_annual = temp_results['annual']
    df_global_temp = temp_results['global']
    
    # ============================================================
    # STEP 2: Load and Process PWT Data
    # ============================================================
    print("\n" + "="*80)
    print("STEP 2: LOADING PWT ECONOMIC DATA")
    print("="*80)
    
    pwt_file = DATA_ORIGINAL / "pwt110_data.xlsx"
    df_pwt = load_pwt_data(file_path=pwt_file)
    df_pwt = prepare_pwt_for_panel(df_pwt)
    
    print(f"\n  PWT data loaded:")
    print(f"    Countries: {df_pwt['countrycode'].nunique()}")
    print(f"    Years: {df_pwt['year'].min():.0f} - {df_pwt['year'].max():.0f}")
    print(f"    Observations: {len(df_pwt):,}")
    
    # ============================================================
    # STEP 3: Construct Global Temperature Shocks
    # ============================================================
    print("\n" + "="*80)
    print("STEP 3: CONSTRUCTING GLOBAL TEMPERATURE SHOCKS")
    print("="*80)
    
    # Prepare global temp for shock construction
    df_global_ts = df_global_temp.set_index('year').copy()
    
    # Use area-weighted as baseline (matching paper convention)
    temp_var = 'gtmp_area_weighted'
    
    if temp_var not in df_global_ts.columns:
        # Fallback to first available temp column
        temp_cols = [c for c in df_global_ts.columns if 'temp' in c.lower() or 'gtmp' in c.lower()]
        if temp_cols:
            temp_var = temp_cols[0]
            df_global_ts[f'gtmp_area_weighted'] = df_global_ts[temp_var]
        else:
            raise ValueError("No temperature variable found in global data")
    
    # Filter to main sample for shock construction
    df_global_ts = df_global_ts[
        (df_global_ts.index >= MAIN_SAMPLE_START) & 
        (df_global_ts.index <= MAIN_SAMPLE_END)
    ].copy()
    
    # Construct all shock variants
    df_shocks_global = construct_all_shock_variants(df_global_ts, temp_var='gtmp_area_weighted')
    
    # Merge shocks back to full global series
    df_global_with_shocks = df_global_ts.join(df_shocks_global, how='outer')
    
    # Save global temperature with shocks
    save_processed_data(
        df_global_with_shocks.reset_index(),
        'temperature_global_with_shocks.parquet',
        "Global temperature series with all shock variants"
    )
    
    # ============================================================
    # STEP 4: Create Panel Dataset
    # ============================================================
    print("\n" + "="*80)
    print("STEP 4: CREATING PANEL DATASET")
    print("="*80)
    
    # Create country-level shocks (optional, for Section 7)
    print("\n  Creating country-level temperature shocks...")
    try:
        df_country_shocks = create_country_temperature_shocks(
            df_climate_annual, temp_var='tmp', h=2, p=2
        )
    except Exception as e:
        print(f"  ⚠ Could not create country shocks: {e}")
        print("  Continuing without country-level shocks...")
        df_country_shocks = None
    
    # Merge PWT + climate + shocks
    print("\n  Merging datasets...")
    df_panel = merge_pwt_climate(df_pwt, df_climate_annual, df_country_shocks)
    
    # Add global shocks to panel (for main analysis)
    print("\n  Adding global shocks to panel...")
    df_global_shocks_long = df_global_with_shocks.reset_index().copy()
    df_global_shocks_long['year'] = df_global_shocks_long['year'].astype(int)
    
    # Create columns for global shocks (all variants)
    shock_cols = [c for c in df_global_shocks_long.columns if 'dtfe' in c or 'dthp' in c or 'dtlp' in c]
    
    # Merge global shocks (same shock for all countries in a year)
    for shock_col in shock_cols:
        df_temp = df_global_shocks_long[['year', shock_col]].copy()
        df_temp = df_temp.rename(columns={shock_col: f'global_{shock_col}'})
        df_panel = df_panel.merge(df_temp, on='year', how='left')
    
    # Create baseline variables for heterogeneity
    print("\n  Creating baseline variables...")
    df_panel = create_baseline_variables(df_panel, baseline_years=[1957, 1958, 1959])
    
    # Save panel dataset
    panel_path = DATA_WORK / "panel_pwt_climate_full.parquet"
    save_processed_data(df_panel, panel_path.name, "Complete panel dataset for replication")
    
    # ============================================================
    # STEP 5: Create Time-Series Dataset
    # ============================================================
    print("\n" + "="*80)
    print("STEP 5: CREATING TIME-SERIES DATASET")
    print("="*80)
    
    # Aggregate world GDP from PWT
    print("\n  Aggregating world GDP...")
    
    # For world GDP, we need to aggregate country GDP
    if 'rgdpna' in df_pwt.columns and 'pop' in df_pwt.columns:
        # Compute world totals
        df_world = df_pwt.groupby('year').agg({
            'rgdpna': 'sum',
            'pop': 'sum'
        }).reset_index()
        
        df_world['rgdppc_world'] = df_world['rgdpna'] / df_world['pop']
        df_world['lnrgdppc_world'] = np.log(df_world['rgdppc_world'])
        df_world['dlnrgdppc_world'] = df_world['lnrgdppc_world'].diff()
        
        # Merge with global temperature and shocks
        df_ts = df_world.merge(
            df_global_with_shocks.reset_index(),
            on='year',
            how='inner'
        )
        
        # Filter to main sample
        df_ts = df_ts[
            (df_ts['year'] >= MAIN_SAMPLE_START) & 
            (df_ts['year'] <= MAIN_SAMPLE_END)
        ].copy()
        
        # Save time-series dataset
        ts_path = DATA_WORK / "timeseries_world.parquet"
        save_processed_data(df_ts, ts_path.name, "Time-series dataset for world analysis")
        
        print(f"\n  Time-series data:")
        print(f"    Years: {df_ts['year'].min():.0f} - {df_ts['year'].max():.0f}")
        print(f"    Observations: {len(df_ts)}")
    else:
        print("  ⚠ PWT data missing rgdpna or pop - skipping world aggregation")
        df_ts = None
    
    # ============================================================
    # SUMMARY
    # ============================================================
    print("\n" + "="*80)
    print("DATA PIPELINE COMPLETE")
    print("="*80)
    
    print(f"\n✓ Generated datasets:")
    print(f"  1. Country-level annual climate: {DATA_WORK / 'climate_country_annual.parquet'}")
    print(f"  2. Global temperature series: {DATA_WORK / 'temperature_global.parquet'}")
    print(f"  3. Global temperature with shocks: {DATA_WORK / 'temperature_global_with_shocks.parquet'}")
    print(f"  4. Panel dataset: {panel_path}")
    if df_ts is not None:
        print(f"  5. Time-series dataset: {ts_path}")
    
    print(f"\n✓ Ready for analysis:")
    print(f"  - Time-series LPs: use {ts_path if df_ts is not None else 'timeseries_world.parquet'}")
    print(f"  - Panel LPs: use {panel_path}")
    print(f"  - Robustness: use global shocks from temperature_global_with_shocks.parquet")
    
    return {
        'panel': df_panel,
        'timeseries': df_ts,
        'global_temp': df_global_with_shocks,
        'climate_annual': df_climate_annual
    }


if __name__ == "__main__":
    results = create_complete_dataset()

