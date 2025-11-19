"""
Feature Engineering for Local Climate Analysis
Extension of Bilal & Känzig (2024)

Creates standardized climate anomalies and event indicators from raw climate data.
Per Extension Section 3.1: TempAnom, PrecipAnom, PETAnom, WindAnom
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

from .config import DATA_WORK, DATA_ORIGINAL, MAIN_SAMPLE_START, MAIN_SAMPLE_END
from .data_loader import save_processed_data, load_processed_data


def compute_climatology(df_climate, baseline_years=[1950, 1980], 
                        temp_var='tmp', precip_var='pre', 
                        pet_var='pet', wind_var=None):
    """
    Compute climatology (baseline means and standard deviations) for climate variables.
    
    Parameters
    ----------
    df_climate : DataFrame
        Climate data (country-year or country-month level)
    baseline_years : list
        Years to use for climatology
    temp_var : str
        Temperature variable name
    precip_var : str
        Precipitation variable name
    pet_var : str
        PET variable name
    wind_var : str, optional
        Wind variable name (if available)
    
    Returns
    -------
    climatology : DataFrame
        Country-level climatology (mean, std) for each variable
    """
    print("="*80)
    print("COMPUTING CLIMATOLOGY")
    print("="*80)
    
    df = df_climate.copy()
    
    # Filter to baseline years
    if 'year' in df.columns:
        df_baseline = df[df['year'].isin(baseline_years)].copy()
        print(f"\n  Using baseline years: {baseline_years}")
        print(f"  Baseline observations: {len(df_baseline):,}")
    else:
        df_baseline = df.copy()
    
    # Compute country-level statistics
    climatology_data = []
    
    climate_vars = {
        'temperature': temp_var,
        'precipitation': precip_var,
        'pet': pet_var
    }
    
    if wind_var and wind_var in df.columns:
        climate_vars['wind'] = wind_var
    
    for var_name, var_col in climate_vars.items():
        if var_col not in df_baseline.columns:
            print(f"  ⚠ {var_name} variable '{var_col}' not found, skipping")
            continue
        
        # Compute by country
        country_stats = df_baseline.groupby('countrycode')[var_col].agg(['mean', 'std']).reset_index()
        country_stats = country_stats.rename(columns={
            'mean': f'{var_name}_mean',
            'std': f'{var_name}_std'
        })
        
        climatology_data.append(country_stats)
        print(f"  {var_name}: computed for {len(country_stats)} countries")
    
    # Merge all climatology
    if len(climatology_data) > 0:
        climatology = climatology_data[0]
        for df_stat in climatology_data[1:]:
            climatology = climatology.merge(df_stat, on='countrycode', how='outer')
        
        print(f"\n  Climatology summary:")
        print(f"    Countries: {len(climatology)}")
        print(f"    Variables: {list(climatology.columns)[1:]}")
        
        return climatology
    
    return None


def create_climate_anomalies(df_climate, climatology, 
                            temp_var='tmp', precip_var='pre', 
                            pet_var='pet', wind_var=None):
    """
    Create standardized climate anomalies.
    
    For each variable: Anomaly = (Value - Climatology_Mean) / Climatology_Std
    
    Parameters
    ----------
    df_climate : DataFrame
        Climate data
    climatology : DataFrame
        Climatology statistics (from compute_climatology)
    temp_var : str
        Temperature variable
    precip_var : str
        Precipitation variable
    pet_var : str
        PET variable
    wind_var : str, optional
        Wind variable
    
    Returns
    -------
    df_with_anomalies : DataFrame
        Climate data with anomaly columns
    """
    print("\n" + "="*80)
    print("CREATING CLIMATE ANOMALIES")
    print("="*80)
    
    df = df_climate.copy()
    
    # Merge climatology
    df = df.merge(climatology, on='countrycode', how='left')
    
    # Create anomalies
    anomaly_mappings = [
        ('temp', temp_var, 'temperature'),
        ('precip', precip_var, 'precipitation'),
        ('pet', pet_var, 'pet')
    ]
    
    if wind_var and wind_var in df.columns:
        anomaly_mappings.append(('wind', wind_var, 'wind'))
    
    for anomaly_name, var_col, climatology_prefix in anomaly_mappings:
        if var_col not in df.columns:
            continue
        
        mean_col = f'{climatology_prefix}_mean'
        std_col = f'{climatology_prefix}_std'
        
        if mean_col in df.columns and std_col in df.columns:
            # Standardized anomaly
            df[f'{anomaly_name}_anom'] = (df[var_col] - df[mean_col]) / df[std_col]
            
            # Handle infinite/NaN values
            df[f'{anomaly_name}_anom'] = df[f'{anomaly_name}_anom'].replace([np.inf, -np.inf], np.nan)
            
            print(f"  Created {anomaly_name}_anom: mean={df[f'{anomaly_name}_anom'].mean():.3f}, "
                  f"std={df[f'{anomaly_name}_anom'].std():.3f}")
    
    return df


def create_extreme_event_indicators(df_climate, climatology=None,
                                   percentiles={'heat': 0.95, 'cold': 0.05, 
                                               'drought': 0.25, 'wet': 0.75}):
    """
    Create extreme event indicators based on percentile thresholds.
    
    Parameters
    ----------
    df_climate : DataFrame
        Climate data
    climatology : DataFrame, optional
        Climatology (if None, computed from data)
    percentiles : dict
        Percentile thresholds for extremes
    
    Returns
    -------
    df_with_extremes : DataFrame
        Climate data with extreme event indicators
    """
    print("\n" + "="*80)
    print("CREATING EXTREME EVENT INDICATORS")
    print("="*80)
    
    df = df_climate.copy()
    
    # Heat waves (high temperature)
    if 'tmp' in df.columns:
        if climatology is not None and 'temperature_mean' in climatology.columns:
            # Merge climatology if not already merged
            if 'temperature_mean' not in df.columns:
                df = df.merge(climatology[['countrycode', 'temperature_mean', 'temperature_std']], 
                            on='countrycode', how='left')
            # Use country-specific thresholds
            threshold_heat = df['temperature_mean'] + stats.norm.ppf(percentiles['heat']) * df['temperature_std']
            df['extreme_heat'] = (df['tmp'] > threshold_heat).astype(int)
        else:
            # Global percentile
            threshold = df['tmp'].quantile(percentiles['heat'])
            df['extreme_heat'] = (df['tmp'] > threshold).astype(int)
        print(f"  Extreme heat events: {df['extreme_heat'].sum():,}")
    
    # Cold spells (low temperature)
    if 'tmp' in df.columns:
        if climatology is not None and 'temperature_mean' in climatology.columns:
            threshold_cold = df['temperature_mean'] + stats.norm.ppf(percentiles['cold']) * df['temperature_std']
            df['extreme_cold'] = (df['tmp'] < threshold_cold).astype(int)
        else:
            threshold = df['tmp'].quantile(percentiles['cold'])
            df['extreme_cold'] = (df['tmp'] < threshold).astype(int)
        print(f"  Extreme cold events: {df['extreme_cold'].sum():,}")
    
    # Drought (low precipitation)
    if 'pre' in df.columns:
        if climatology is not None and 'precipitation_mean' in climatology.columns:
            threshold_drought = df['precipitation_mean'] * percentiles['drought']
            df['extreme_drought'] = (df['pre'] < threshold_drought).astype(int)
        else:
            threshold = df['pre'].quantile(percentiles['drought'])
            df['extreme_drought'] = (df['pre'] < threshold).astype(int)
        print(f"  Extreme drought events: {df['extreme_drought'].sum():,}")
    
    # Wet extremes (high precipitation)
    if 'pre' in df.columns:
        if climatology is not None and 'precipitation_mean' in climatology.columns:
            threshold_wet = df['precipitation_mean'] * (2 - percentiles['wet'])
            df['extreme_wet'] = (df['pre'] > threshold_wet).astype(int)
        else:
            threshold = df['pre'].quantile(percentiles['wet'])
            df['extreme_wet'] = (df['pre'] > threshold).astype(int)
        print(f"  Extreme wet events: {df['extreme_wet'].sum():,}")
    
    # Composite: any extreme
    extreme_cols = [c for c in df.columns if c.startswith('extreme_')]
    if extreme_cols:
        df['any_extreme_climate'] = df[extreme_cols].max(axis=1)
        print(f"  Any extreme climate event: {df['any_extreme_climate'].sum():,}")
    
    return df


def merge_with_disasters(df_climate, disaster_file=None):
    """
    Merge climate data with disaster event counts.
    
    Parameters
    ----------
    df_climate : DataFrame
        Climate data (country-year level)
    disaster_file : Path, optional
        Path to disaster panel
    
    Returns
    -------
    df_merged : DataFrame
        Climate + disaster data
    """
    if disaster_file is None:
        disaster_file = DATA_WORK / "disasters_panel.parquet"
    
    if not disaster_file.exists():
        print(f"  ⚠ Disaster panel not found: {disaster_file}")
        return df_climate
    
    print(f"\nMerging with disaster data...")
    df_disasters = pd.read_parquet(disaster_file)
    
    # Merge on countrycode and year
    df_merged = df_climate.merge(
        df_disasters,
        on=['countrycode', 'year'],
        how='left'
    )
    
    # Fill missing disaster counts with 0
    disaster_cols = [c for c in df_disasters.columns 
                    if c not in ['countrycode', 'year']]
    for col in disaster_cols:
        if col in df_merged.columns:
            df_merged[col] = df_merged[col].fillna(0)
    
    print(f"  Merged: {len(df_merged)} observations")
    print(f"  Disaster variables added: {disaster_cols[:5]}...")
    
    return df_merged


def create_local_climate_panel():
    """
    Create complete local climate panel with anomalies and events.
    
    This is the main function that orchestrates feature engineering.
    """
    print("="*80)
    print("FEATURE ENGINEERING: LOCAL CLIMATE PANEL")
    print("Extension of Bilal & Känzig (2024)")
    print("="*80)
    
    # Load annual climate data
    climate_file = DATA_WORK / "climate_country_annual.parquet"
    if not climate_file.exists():
        raise FileNotFoundError(f"Climate data not found: {climate_file}")
    
    print(f"\nLoading climate data from: {climate_file}")
    df_climate = pd.read_parquet(climate_file)
    
    print(f"  Shape: {df_climate.shape}")
    print(f"  Countries: {df_climate['countrycode'].nunique()}")
    print(f"  Years: {df_climate['year'].min():.0f} - {df_climate['year'].max():.0f}")
    
    # 1. Compute climatology
    print("\n" + "="*80)
    climatology = compute_climatology(
        df_climate, 
        baseline_years=list(range(1950, 1981)),  # 1950-1980 baseline
        temp_var='tmp',
        precip_var='pre',
        pet_var='pet'
    )
    
    # Save climatology
    if climatology is not None:
        save_processed_data(climatology, 'climatology_country.parquet',
                          "Country-level climatology (1950-1980 baseline)")
    
    # 2. Create anomalies
    print("\n" + "="*80)
    df_anomalies = create_climate_anomalies(
        df_climate, climatology,
        temp_var='tmp',
        precip_var='pre',
        pet_var='pet'
    )
    
    # 3. Create extreme event indicators
    print("\n" + "="*80)
    df_extremes = create_extreme_event_indicators(
        df_anomalies, climatology
    )
    
    # 4. Merge with disasters
    print("\n" + "="*80)
    df_final = merge_with_disasters(df_extremes)
    
    # Filter to main sample
    df_final = df_final[
        (df_final['year'] >= MAIN_SAMPLE_START) & 
        (df_final['year'] <= MAIN_SAMPLE_END)
    ].copy()
    
    # Summary
    print(f"\n" + "="*80)
    print("FEATURE ENGINEERING COMPLETE")
    print("="*80)
    print(f"\n  Final panel:")
    print(f"    Observations: {len(df_final):,}")
    print(f"    Countries: {df_final['countrycode'].nunique()}")
    print(f"    Years: {df_final['year'].min():.0f} - {df_final['year'].max():.0f}")
    
    # List all climate/event variables
    climate_vars = [c for c in df_final.columns 
                   if any(x in c.lower() for x in ['tmp', 'pre', 'pet', 'anom', 'extreme', 
                                                    'flood', 'storm', 'drought', 'earthquake',
                                                    'volcanic', 'wildfire'])]
    print(f"\n  Climate/Event variables ({len(climate_vars)}):")
    for var in climate_vars[:15]:
        print(f"    - {var}")
    if len(climate_vars) > 15:
        print(f"    ... and {len(climate_vars) - 15} more")
    
    # Save
    output_file = DATA_WORK / "local_climate_panel.parquet"
    save_processed_data(df_final, output_file.name,
                       "Local climate panel with anomalies and events")
    
    print(f"\n✓ Saved to: {output_file}")
    
    return df_final


def main():
    """Main function."""
    df_panel = create_local_climate_panel()
    return df_panel


if __name__ == "__main__":
    df = main()

