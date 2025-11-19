"""
Create Disaster Panel Dataset

Creates a country-year panel dataset counting disasters by type.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from .config import DATA_ORIGINAL, DATA_WORK, MAIN_SAMPLE_START, MAIN_SAMPLE_END
from .data_loader import save_processed_data


def create_disaster_panel(file_path=None, use_iso=True):
    """
    Create country-year panel with disaster counts by type.
    
    Parameters
    ----------
    file_path : str or Path, optional
        Path to emdat_disasters.xlsx
    use_iso : bool
        If True, use ISO 3-letter codes; if False, use country names
    
    Returns
    -------
    df_panel : DataFrame
        Panel dataset with columns: countrycode (or country), year, and disaster counts
    """
    if file_path is None:
        file_path = DATA_ORIGINAL / "emdat_disasters.xlsx"
    
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Disaster data not found: {file_path}")
    
    print("="*80)
    print("CREATING DISASTER PANEL DATASET")
    print("="*80)
    
    # Load data
    print(f"\nLoading data from: {file_path}")
    df = pd.read_excel(file_path, sheet_name=0)
    
    print(f"  Raw data: {len(df)} events")
    print(f"  Columns: {len(df.columns)}")
    
    # Filter to selected disaster types
    selected_types = [
        'Flood',
        'Storm',
        'Epidemic',
        'Earthquake',
        'Mass movement (wet)',
        'Drought',
        'Extreme temperature',
        'Wildfire',
        'Volcanic activity',
        'Infestation',
        'Mass movement (dry)'
    ]
    
    print(f"\nFiltering to {len(selected_types)} disaster types...")
    df_filtered = df[df['Disaster Type'].isin(selected_types)].copy()
    print(f"  Filtered events: {len(df_filtered)}")
    
    # Check disaster type distribution
    print(f"\n  Disaster type distribution:")
    type_counts = df_filtered['Disaster Type'].value_counts()
    for disaster_type, count in type_counts.items():
        print(f"    {disaster_type}: {count}")
    
    # Select and rename columns
    if use_iso:
        country_col = 'ISO'
        country_name = 'countrycode'
        print(f"\nUsing ISO 3-letter codes from '{country_col}' column")
    else:
        country_col = 'Country'
        country_name = 'country'
        print(f"\nUsing country names from '{country_col}' column")
    
    # Check if columns exist
    required_cols = ['Disaster Type', 'Start Year', country_col]
    missing = [c for c in required_cols if c not in df_filtered.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    # Create clean dataset
    df_clean = df_filtered[[country_col, 'Start Year', 'Disaster Type']].copy()
    
    # Rename columns
    df_clean = df_clean.rename(columns={
        country_col: country_name,
        'Start Year': 'year',
        'Disaster Type': 'disaster_type'
    })
    
    # Clean country codes (remove NaN, whitespace)
    df_clean = df_clean.dropna(subset=[country_name, 'year', 'disaster_type'])
    df_clean[country_name] = df_clean[country_name].astype(str).str.strip()
    df_clean['year'] = df_clean['year'].astype(int)
    
    # Filter to main sample years
    df_clean = df_clean[
        (df_clean['year'] >= MAIN_SAMPLE_START) & 
        (df_clean['year'] <= MAIN_SAMPLE_END)
    ].copy()
    
    print(f"\n  After filtering to {MAIN_SAMPLE_START}-{MAIN_SAMPLE_END}: {len(df_clean)} events")
    
    # Create standardized disaster type names (for column names)
    disaster_type_map = {
        'Flood': 'flood',
        'Storm': 'storm',
        'Epidemic': 'epidemic',
        'Earthquake': 'earthquake',
        'Mass movement (wet)': 'mass_movement_wet',
        'Drought': 'drought',
        'Extreme temperature': 'extreme_temp',
        'Wildfire': 'wildfire',
        'Volcanic activity': 'volcanic',
        'Infestation': 'infestation',
        'Mass movement (dry)': 'mass_movement_dry'
    }
    
    df_clean['disaster_type_clean'] = df_clean['disaster_type'].map(disaster_type_map)
    
    # Create panel: count disasters by country, year, and type
    print(f"\nCreating panel dataset (country-year with disaster counts)...")
    
    # Method 1: Count by country-year-type, then pivot
    panel_counts = df_clean.groupby([country_name, 'year', 'disaster_type_clean']).size().reset_index(name='count')
    
    # Pivot to create columns for each disaster type
    df_panel = panel_counts.pivot_table(
        index=[country_name, 'year'],
        columns='disaster_type_clean',
        values='count',
        fill_value=0
    ).reset_index()
    
    # Add total disasters column
    disaster_cols = [c for c in df_panel.columns if c not in [country_name, 'year']]
    df_panel['total_disasters'] = df_panel[disaster_cols].sum(axis=1)
    
    # Sort
    df_panel = df_panel.sort_values([country_name, 'year']).reset_index(drop=True)
    
    print(f"\n  Panel created:")
    print(f"    Observations: {len(df_panel):,}")
    print(f"    Countries: {df_panel[country_name].nunique()}")
    print(f"    Years: {df_panel['year'].min():.0f} - {df_panel['year'].max():.0f}")
    print(f"    Disaster type columns: {disaster_cols}")
    
    # Summary statistics
    print(f"\n  Summary statistics:")
    print(f"    Total disaster events: {df_panel[disaster_cols].sum().sum():,}")
    print(f"    Mean disasters per country-year: {df_panel['total_disasters'].mean():.2f}")
    print(f"    Countries with disasters: {(df_panel['total_disasters'] > 0).sum():,} country-years")
    
    print(f"\n  Disaster counts by type:")
    for col in disaster_cols:
        total = df_panel[col].sum()
        pct = 100 * total / df_panel[disaster_cols].sum().sum() if df_panel[disaster_cols].sum().sum() > 0 else 0
        print(f"    {col}: {total:,} ({pct:.1f}%)")
    
    # Check coverage
    print(f"\n  Coverage:")
    print(f"    Country-years with at least one disaster: {(df_panel['total_disasters'] > 0).sum():,}")
    print(f"    Country-years with zero disasters: {(df_panel['total_disasters'] == 0).sum():,}")
    
    return df_panel


def main():
    """Main function to create and save disaster panel."""
    print("="*80)
    print("DISASTER PANEL CREATION")
    print("="*80)
    
    # Create panel with ISO codes (better for merging)
    df_panel_iso = create_disaster_panel(use_iso=True)
    
    # Save
    output_file = DATA_WORK / "disasters_panel.parquet"
    save_processed_data(df_panel_iso, output_file.name, 
                       "Country-year disaster counts panel (by type)")
    
    print(f"\n{'='*80}")
    print("PANEL CREATION COMPLETE")
    print(f"{'='*80}")
    print(f"\n✓ Saved panel to: {output_file}")
    print(f"  Shape: {df_panel_iso.shape}")
    print(f"  Columns: {list(df_panel_iso.columns)}")
    
    # Show sample
    print(f"\nSample data (first 10 rows):")
    print(df_panel_iso.head(10).to_string())
    
    # Show sample by country
    print(f"\nSample by country (first country with most disasters):")
    country_totals = df_panel_iso.groupby('countrycode')['total_disasters'].sum().sort_values(ascending=False)
    top_country = country_totals.index[0]
    df_sample = df_panel_iso[df_panel_iso['countrycode'] == top_country].head(10)
    print(f"\n  {top_country} (total disasters: {country_totals[top_country]:.0f}):")
    print(df_sample.to_string())
    
    return df_panel_iso


if __name__ == "__main__":
    df_panel = main()

