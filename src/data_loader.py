"""
Data loading and preprocessing for Bilal & Känzig replication
"""
import pandas as pd
import numpy as np
import pyreadstat
from pathlib import Path
from .config import DATA_ORIGINAL, DATA_WORK, MAIN_SAMPLE_START, MAIN_SAMPLE_END
from .utils import summarize_shock_series


def load_micc_data(file_path=None):
    """
    Load the micc_data.dta file and perform initial processing.
    
    Parameters
    ----------
    file_path : str or Path, optional
        Path to micc_data.dta. If None, uses default location.
    
    Returns
    -------
    df : DataFrame
        Processed dataset
    meta : dict
        Metadata from Stata file
    """
    if file_path is None:
        file_path = DATA_ORIGINAL / "micc_data.dta"
    
    print(f"Loading data from: {file_path}")
    df, meta = pyreadstat.read_dta(str(file_path))
    
    # Ensure year is integer
    if 'year' in df.columns:
        df['year'] = df['year'].astype(int)
        df = df.sort_values('year').reset_index(drop=True)
    
    print(f"\nData loaded: {len(df)} observations, {len(df.columns)} variables")
    print(f"Year range: {df['year'].min()} to {df['year'].max()}")
    print(f"\nVariables:")
    for col in df.columns:
        non_null = df[col].notna().sum()
        print(f"  {col}: {non_null} non-null values")
    
    return df, meta


def prepare_time_series_data(df, start_year=None, end_year=None):
    """
    Prepare time-series dataset for local projections.
    
    Parameters
    ----------
    df : DataFrame
        Raw data
    start_year : int, optional
        Start year for sample (default from config)
    end_year : int, optional
        End year for sample (default from config)
    
    Returns
    -------
    df_ts : DataFrame
        Processed time-series data
    """
    df = df.copy()
    
    if start_year is None:
        start_year = MAIN_SAMPLE_START
    if end_year is None:
        end_year = MAIN_SAMPLE_END
    
    # Filter sample
    mask = (df['year'] >= start_year) & (df['year'] <= end_year)
    df_ts = df[mask].copy().reset_index(drop=True)
    
    # Create growth rates
    if 'lnrgdppc_world_pwt' in df_ts.columns:
        df_ts['dlnrgdppc_world_pwt'] = df_ts['lnrgdppc_world_pwt'].diff()
    
    if 'lnpoil_wti' in df_ts.columns:
        df_ts['dlnpoil_wti'] = df_ts['lnpoil_wti'].diff()
    
    # Set year as index for easier time operations
    df_ts = df_ts.set_index('year')
    
    print(f"\nTime-series data prepared:")
    print(f"  Sample: {start_year}-{end_year}")
    print(f"  Observations: {len(df_ts)}")
    
    return df_ts


def analyze_data_availability(df):
    """
    Analyze what variables are available and report any missing data.
    
    Parameters
    ----------
    df : DataFrame
        Dataset to analyze
    
    Returns
    -------
    report : dict
        Summary of data availability
    """
    report = {
        'variables': {},
        'missing_data': {},
        'recommendations': []
    }
    
    # Key variables we need
    key_vars = {
        'temperature': ['gtmp_bkly_aw', 'gtmp_noaa_aw'],
        'temperature_shocks': ['gtmp_bkly_aw_dtfe2s', 'gtmp_bkly_aw_dtfe1s',
                             'gtmp_noaa_aw_dtfe2s', 'gtmp_noaa_aw_dtfe1s'],
        'outcomes': ['lnrgdppc_world_pwt', 'lnrgdppc_world_wdi'],
        'controls': ['treasury1y', 'lnpoil_wti', 'recessiondates']
    }
    
    print("\n=== DATA AVAILABILITY ANALYSIS ===")
    
    for category, vars_list in key_vars.items():
        available = []
        missing = []
        
        for var in vars_list:
            if var in df.columns:
                available.append(var)
                n_valid = df[var].notna().sum()
                pct_valid = 100 * n_valid / len(df)
                
                report['variables'][var] = {
                    'available': True,
                    'n_valid': n_valid,
                    'pct_valid': pct_valid
                }
                
                if pct_valid < 90:
                    report['missing_data'][var] = f"{pct_valid:.1f}% valid"
            else:
                missing.append(var)
                report['variables'][var] = {'available': False}
        
        print(f"\n{category.upper()}:")
        if available:
            print(f"  ✓ Available: {', '.join(available)}")
        if missing:
            print(f"  ✗ Missing: {', '.join(missing)}")
    
    # Check main sample coverage
    if 'year' in df.columns:
        main_sample = df[(df['year'] >= MAIN_SAMPLE_START) & 
                        (df['year'] <= MAIN_SAMPLE_END)]
        
        print(f"\nMain sample ({MAIN_SAMPLE_START}-{MAIN_SAMPLE_END}):")
        print(f"  Years available: {len(main_sample)}")
        
        # Check key variables in main sample
        if 'gtmp_bkly_aw_dtfe2s' in df.columns:
            shock_valid = main_sample['gtmp_bkly_aw_dtfe2s'].notna().sum()
            print(f"  Temperature shock (fe2s) valid: {shock_valid}/{len(main_sample)}")
        
        if 'lnrgdppc_world_pwt' in df.columns:
            gdp_valid = main_sample['lnrgdppc_world_pwt'].notna().sum()
            print(f"  GDP per capita valid: {gdp_valid}/{len(main_sample)}")
    
    # Recommendations
    if 'gtmp_bkly_aw_dtfe2s' not in df.columns:
        report['recommendations'].append(
            "Temperature shock (fe2s) not found. Will need to construct from temperature series."
        )
    else:
        print("\n✓ Temperature shocks already constructed in data file!")
    
    if len(report['recommendations']) > 0:
        print("\nRecommendations:")
        for rec in report['recommendations']:
            print(f"  - {rec}")
    
    return report


def save_processed_data(df, filename, description=""):
    """
    Save processed data to parquet format.
    
    Parameters
    ----------
    df : DataFrame
        Data to save
    filename : str
        Filename (will be saved in data_work/)
    description : str
        Description of the data
    """
    filepath = DATA_WORK / filename
    
    # Convert index to column if it's a datetime or year index
    df_save = df.reset_index() if df.index.name else df.copy()
    
    df_save.to_parquet(filepath, index=False)
    print(f"\nSaved {description} to: {filepath}")
    
    return filepath


def load_processed_data(filename):
    """
    Load processed data from parquet format.
    
    Parameters
    ----------
    filename : str
        Filename (will be loaded from data_work/)
    
    Returns
    -------
    df : DataFrame
        Loaded data
    """
    filepath = DATA_WORK / filename
    
    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")
    
    df = pd.read_parquet(filepath)
    print(f"Loaded data from: {filepath}")
    print(f"  Shape: {df.shape}")
    
    return df

