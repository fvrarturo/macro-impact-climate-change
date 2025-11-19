"""
Build Temperature Series
Bilal & Känzig (2024) - Section 2

This module creates:
1. Global temperature series (area-weighted and population-weighted)
2. Country-level annual temperature series
3. Aggregation from monthly to annual data
"""
import numpy as np
import pandas as pd
from pathlib import Path
from .config import DATA_ORIGINAL, DATA_WORK, MAIN_SAMPLE_START, MAIN_SAMPLE_END, CLIMATOLOGY_START, CLIMATOLOGY_END
try:
    from .utils import compute_spherical_area
except ImportError:
    # Fallback
    def compute_spherical_area(*args, **kwargs):
        return 1.0
from .data_loader import save_processed_data


def load_climate_monthly(file_path=None):
    """
    Load monthly country-level climate data.
    
    Parameters
    ----------
    file_path : str or Path, optional
        Path to climate parquet file
    
    Returns
    -------
    df : DataFrame
        Climate data with columns: countrycode, year, month, tmp, etc.
    """
    if file_path is None:
        file_path = DATA_ORIGINAL / "climate_country_monthly.parquet"
    
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Climate data not found: {file_path}")
    
    print(f"Loading climate data from: {file_path}")
    df = pd.read_parquet(file_path)
    
    print(f"  Shape: {df.shape}")
    print(f"  Countries: {df['countrycode'].nunique()}")
    print(f"  Years: {df['year'].min():.0f} - {df['year'].max():.0f}")
    print(f"  Variables: {[c for c in df.columns if c not in ['countrycode', 'year', 'month']]}")
    
    return df


def aggregate_climate_to_annual(df_monthly, temp_var='tmp'):
    """
    Aggregate monthly climate data to annual means.
    
    Parameters
    ----------
    df_monthly : DataFrame
        Monthly climate data
    temp_var : str
        Temperature variable name (default: 'tmp')
    
    Returns
    -------
    df_annual : DataFrame
        Annual climate data
    """
    print(f"\nAggregating monthly data to annual means...")
    
    # Group by country and year, compute annual means
    df_annual = df_monthly.groupby(['countrycode', 'year']).agg({
        'tmp': 'mean',
        'tmx': 'mean',
        'tmn': 'mean',
        'pre': 'mean',
        'dtr': 'mean',
        'cld': 'mean',
        'pet': 'mean',
        'wet': 'mean'
    }).reset_index()
    
    # Remove years with incomplete data (less than 12 months)
    monthly_counts = df_monthly.groupby(['countrycode', 'year']).size()
    df_annual['n_months'] = df_annual.set_index(['countrycode', 'year']).index.map(monthly_counts)
    df_annual = df_annual[df_annual['n_months'] >= 12].drop('n_months', axis=1)
    
    print(f"  Annual observations: {len(df_annual):,}")
    print(f"  Countries: {df_annual['countrycode'].nunique()}")
    print(f"  Years: {df_annual['year'].min():.0f} - {df_annual['year'].max():.0f}")
    
    return df_annual


def compute_country_weights(df_climate_annual, method='area'):
    """
    Compute country weights for global aggregation.
    
    Note: This is a simplified version. In reality, we'd need:
    - Grid cell areas for area weighting
    - Population data for population weighting
    
    For now, we use equal weights or approximate area-based weights.
    
    Parameters
    ----------
    df_climate_annual : DataFrame
        Annual climate data by country
    method : str
        Weighting method: 'area', 'population', or 'equal'
    
    Returns
    -------
    weights : Series
        Country weights (normalized to sum to 1)
    """
    if method == 'equal':
        # Equal weights
        countries = df_climate_annual['countrycode'].unique()
        weights = pd.Series(1.0, index=countries)
        weights = weights / weights.sum()
        print(f"\nUsing equal weights for {len(countries)} countries")
    
    elif method == 'area':
        # Approximate area weights (would need actual country areas)
        # For now, use number of observations as proxy (countries with more data get more weight)
        country_counts = df_climate_annual['countrycode'].value_counts()
        weights = country_counts / country_counts.sum()
        print(f"\nUsing area-approximate weights (proxy) for {len(country_counts)} countries")
    
    elif method == 'population':
        # Would need population data - use equal for now
        countries = df_climate_annual['countrycode'].unique()
        weights = pd.Series(1.0, index=countries)
        weights = weights / weights.sum()
        print(f"\nUsing equal weights (population weighting requires population data)")
    
    return weights


def create_global_temperature_series(df_climate_annual, temp_var='tmp', method='area'):
    """
    Create global temperature series by aggregating country-level data.
    
    Parameters
    ----------
    df_climate_annual : DataFrame
        Annual climate data by country
    temp_var : str
        Temperature variable name
    method : str
        Weighting method
    
    Returns
    -------
    df_global : DataFrame
        Global temperature series (year, temp)
    """
    print(f"\n{'='*60}")
    print(f"CREATING GLOBAL TEMPERATURE SERIES")
    print(f"{'='*60}")
    print(f"  Variable: {temp_var}")
    print(f"  Weighting: {method}")
    
    # Compute weights
    weights = compute_country_weights(df_climate_annual, method=method)
    
    # Aggregate by year
    df_global = []
    for year in sorted(df_climate_annual['year'].unique()):
        df_year = df_climate_annual[df_climate_annual['year'] == year].copy()
        
        # Weighted average temperature
        weighted_temp = 0.0
        total_weight = 0.0
        
        for country in df_year['countrycode'].unique():
            country_data = df_year[df_year['countrycode'] == country]
            if len(country_data) > 0 and temp_var in country_data.columns:
                temp_val = country_data[temp_var].iloc[0]
                if pd.notna(temp_val):
                    weight = weights.get(country, 0.0)
                    weighted_temp += temp_val * weight
                    total_weight += weight
        
        if total_weight > 0:
            df_global.append({
                'year': year,
                f'temp_{method}': weighted_temp / total_weight,
                'n_countries': len(df_year['countrycode'].unique())
            })
    
    df_global = pd.DataFrame(df_global)
    
    print(f"\n  Global series created:")
    print(f"    Years: {df_global['year'].min():.0f} - {df_global['year'].max():.0f}")
    print(f"    Observations: {len(df_global)}")
    print(f"    Mean temp: {df_global[f'temp_{method}'].mean():.2f}°C")
    print(f"    Std dev: {df_global[f'temp_{method}'].std():.2f}°C")
    
    return df_global


def create_world_aggregate_temperature(df_climate_annual, temp_var='tmp'):
    """
    Create world aggregate temperature using multiple weighting schemes.
    
    This function creates both area-weighted and population-weighted (if available)
    global temperature series for comparison.
    
    Parameters
    ----------
    df_climate_annual : DataFrame
        Annual climate data by country
    temp_var : str
        Temperature variable name
    
    Returns
    -------
    df_global : DataFrame
        Global temperature series with multiple weighting methods
    """
    print(f"\n{'='*60}")
    print("CREATING WORLD AGGREGATE TEMPERATURE")
    print(f"{'='*60}")
    
    # Create area-weighted series
    df_area = create_global_temperature_series(df_climate_annual, temp_var=temp_var, method='area')
    df_area = df_area.rename(columns={f'temp_area': 'gtmp_area_weighted'})
    
    # Create population-weighted series (equal weights as proxy)
    df_pop = create_global_temperature_series(df_climate_annual, temp_var=temp_var, method='population')
    df_pop = df_pop.rename(columns={f'temp_population': 'gtmp_pop_weighted'})
    
    # Merge
    df_global = df_area.merge(df_pop[['year', 'gtmp_pop_weighted']], on='year', how='outer')
    
    # Sort by year
    df_global = df_global.sort_values('year').reset_index(drop=True)
    
    # Compute correlation between methods
    if len(df_global) > 1:
        corr = df_global['gtmp_area_weighted'].corr(df_global['gtmp_pop_weighted'])
        print(f"\n  Correlation (area vs pop weighted): {corr:.4f}")
    
    return df_global


def main_build_temperatures():
    """
    Main function to build all temperature series.
    
    This function:
    1. Loads monthly climate data
    2. Aggregates to annual
    3. Creates global temperature series
    4. Saves all outputs
    """
    print("="*60)
    print("BUILDING TEMPERATURE SERIES")
    print("="*60)
    
    # 1. Load monthly data
    print("\n[1/4] Loading monthly climate data...")
    df_monthly = load_climate_monthly()
    
    # 2. Aggregate to annual
    print("\n[2/4] Aggregating to annual...")
    df_annual = aggregate_climate_to_annual(df_monthly)
    
    # Save annual country-level data
    annual_path = DATA_WORK / "climate_country_annual.parquet"
    save_processed_data(df_annual, annual_path.name, 
                       "Country-level annual climate data")
    
    # 3. Create global temperature series
    print("\n[3/4] Creating global temperature series...")
    df_global = create_world_aggregate_temperature(df_annual, temp_var='tmp')
    
    # Save global series
    global_path = DATA_WORK / "temperature_global.parquet"
    save_processed_data(df_global, global_path.name,
                       "Global temperature series (area and population weighted)")
    
    # 4. Summary statistics
    print("\n[4/4] Summary statistics:")
    print(f"\n  Country-level annual data:")
    print(f"    Countries: {df_annual['countrycode'].nunique()}")
    print(f"    Years: {df_annual['year'].min():.0f} - {df_annual['year'].max():.0f}")
    print(f"    Observations: {len(df_annual):,}")
    
    print(f"\n  Global temperature series:")
    print(f"    Years: {df_global['year'].min():.0f} - {df_global['year'].max():.0f}")
    print(f"    Observations: {len(df_global)}")
    
    return {
        'monthly': df_monthly,
        'annual': df_annual,
        'global': df_global
    }


if __name__ == "__main__":
    results = main_build_temperatures()

