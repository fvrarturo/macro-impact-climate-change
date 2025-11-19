"""
Load and Process EM-DAT Disaster Data

Processes EM-DAT disasters dataset for use in:
- Volcano controls (robustness Section 6.3)
- Extreme events analysis (Section 9)
- Additional disaster controls
"""
import numpy as np
import pandas as pd
from pathlib import Path
from .config import DATA_ORIGINAL, DATA_WORK, MAIN_SAMPLE_START, MAIN_SAMPLE_END
from .data_loader import save_processed_data


def load_emdat_disasters(file_path=None):
    """
    Load EM-DAT disasters Excel file.
    
    Parameters
    ----------
    file_path : str or Path, optional
        Path to emdat_disasters.xlsx
    
    Returns
    -------
    df : DataFrame
        Disaster events data
    """
    if file_path is None:
        file_path = DATA_ORIGINAL / "emdat_disasters.xlsx"
    
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Disaster data not found: {file_path}")
    
    print(f"Loading EM-DAT disasters from: {file_path}")
    
    # Read first sheet (usually "EM-DAT Data")
    df = pd.read_excel(file_path, sheet_name=0)
    
    print(f"  Loaded {len(df)} disaster events")
    print(f"  Columns: {len(df.columns)}")
    print(f"  Years: {df['Start Year'].min():.0f} - {df['Start Year'].max():.0f}")
    print(f"  Countries: {df['Country'].nunique()}")
    
    return df


def process_disaster_data(df, filter_year_range=True):
    """
    Process and clean disaster data.
    
    Parameters
    ----------
    df : DataFrame
        Raw EM-DAT data
    filter_year_range : bool
        Whether to filter to main sample years
    
    Returns
    -------
    df_clean : DataFrame
        Processed disaster data
    """
    df = df.copy()
    
    # Standardize column names (lowercase, no spaces)
    df.columns = [c.replace(' ', '_').replace('(', '').replace(')', '').replace(',', '').lower() 
                  for c in df.columns]
    
    # Key columns mapping
    col_map = {
        'disno.': 'disaster_id',
        'start_year': 'year',
        'end_year': 'end_year',
        'disaster_type': 'disaster_type',
        'disaster_subtype': 'disaster_subtype',
        'country': 'country',
        'iso': 'iso_code',
        'total_deaths': 'deaths',
        'no._affected': 'affected',
        'total_affected': 'total_affected',
        'total_damage_000_us$': 'damage_usd',
        'latitude': 'lat',
        'longitude': 'lon'
    }
    
    # Rename columns
    for old_col, new_col in col_map.items():
        if old_col in df.columns:
            df = df.rename(columns={old_col: new_col})
    
    # Filter to relevant years if requested
    if filter_year_range and 'year' in df.columns:
        df = df[(df['year'] >= MAIN_SAMPLE_START) & 
                (df['year'] <= MAIN_SAMPLE_END)].copy()
        print(f"  Filtered to {MAIN_SAMPLE_START}-{MAIN_SAMPLE_END}: {len(df)} events")
    
    # Create year-level summary by country
    if 'year' in df.columns and 'iso_code' in df.columns:
        # Count disasters by type and country-year
        disaster_summary = []
        
        for year in df['year'].unique():
            df_year = df[df['year'] == year].copy()
            
            for country_code in df_year['iso_code'].dropna().unique():
                df_country_year = df_year[df_year['iso_code'] == country_code]
                
                summary = {
                    'year': year,
                    'countrycode': country_code,
                    'n_disasters': len(df_country_year),
                    'n_geophysical': len(df_country_year[df_country_year['disaster_type'] == 'Earthquake']),
                    'n_volcanic': len(df_country_year[df_country_year['disaster_type'] == 'Volcanic activity']),
                    'n_floods': len(df_country_year[df_country_year['disaster_type'] == 'Flood']),
                    'n_storms': len(df_country_year[df_country_year['disaster_type'] == 'Storm']),
                    'n_droughts': len(df_country_year[df_country_year['disaster_type'] == 'Drought']),
                    'n_extreme_temp': len(df_country_year[df_country_year['disaster_type'] == 'Extreme temperature']),
                    'total_deaths': df_country_year['deaths'].sum() if 'deaths' in df_country_year.columns else 0,
                    'total_affected': df_country_year['total_affected'].sum() if 'total_affected' in df_country_year.columns else 0,
                }
                
                disaster_summary.append(summary)
        
        df_summary = pd.DataFrame(disaster_summary)
        
        print(f"\n  Created country-year summary:")
        print(f"    Observations: {len(df_summary)}")
        print(f"    Countries: {df_summary['countrycode'].nunique()}")
        print(f"    Years: {df_summary['year'].min():.0f} - {df_summary['year'].max():.0f}")
        
        return df, df_summary
    
    return df, None


def create_volcano_dummies(df_disasters, global_series=True):
    """
    Create volcano eruption dummy variables for robustness controls.
    
    Parameters
    ----------
    df_disasters : DataFrame
        Disaster data (year-level summary or raw)
    global_series : bool
        If True, create global (world-wide) dummies
        If False, create country-level dummies
    
    Returns
    -------
    df_volcano : DataFrame
        Year or country-year level volcano dummies
    """
    df = df_disasters.copy()
    
    # Check if we have volcano data
    if 'disaster_type' in df.columns:
        # Raw data - filter volcanoes (check multiple possible names)
        df_volcano = df[
            df['disaster_type'].str.contains('volcan', case=False, na=False) |
            df['disaster_type'] == 'Volcanic activity'
        ].copy()
    elif 'disaster_subtype' in df.columns:
        # Try subtype
        df_volcano = df[
            df['disaster_subtype'].str.contains('volcan', case=False, na=False) |
            df['disaster_subtype'].str.contains('ash', case=False, na=False) |
            df['disaster_subtype'].str.contains('lava', case=False, na=False)
        ].copy()
    elif 'n_volcanic' in df.columns:
        # Summary data - use volcanic count
        df_volcano = df[df['n_volcanic'] > 0].copy()
    else:
        print("  ⚠ No volcano data found")
        return None
    
    if global_series:
        # Create global volcano dummies (1 if any major eruption in that year)
        volcano_years = df_volcano['year'].unique() if 'year' in df_volcano.columns else []
        
        # Major eruptions (arbitrary threshold - eruptions with significant deaths or damage)
        major_eruptions = []
        if 'deaths' in df_volcano.columns:
            major = df_volcano[df_volcano['deaths'] > 100]  # More than 100 deaths
            if len(major) > 0:
                major_eruptions.extend(major['year'].unique().tolist())
        
        volcano_dummies = pd.DataFrame({
            'year': range(MAIN_SAMPLE_START, MAIN_SAMPLE_END + 1),
            'volcano_eruption': 0,
            'major_volcano_eruption': 0
        })
        
        volcano_dummies.loc[volcano_dummies['year'].isin(volcano_years), 'volcano_eruption'] = 1
        volcano_dummies.loc[volcano_dummies['year'].isin(major_eruptions), 'major_volcano_eruption'] = 1
        
        print(f"\n  Created global volcano dummies:")
        print(f"    Years with eruptions: {volcano_dummies['volcano_eruption'].sum()}")
        print(f"    Years with major eruptions: {volcano_dummies['major_volcano_eruption'].sum()}")
        
        return volcano_dummies
    
    else:
        # Country-year level
        if 'countrycode' in df_volcano.columns and 'year' in df_volcano.columns:
            volcano_country_year = df_volcano.groupby(['countrycode', 'year']).size().reset_index(name='volcano_dummy')
            volcano_country_year['volcano_dummy'] = 1
            
            print(f"\n  Created country-level volcano dummies:")
            print(f"    Country-year observations: {len(volcano_country_year)}")
            
            return volcano_country_year
        
        return None


def create_extreme_event_indicators(df_disasters, df_climate=None):
    """
    Create extreme event indicators from disaster data.
    
    Can be combined with climate data to create comprehensive extreme event measures.
    
    Parameters
    ----------
    df_disasters : DataFrame
        Disaster summary data (country-year level)
    df_climate : DataFrame, optional
        Climate data to merge with
    
    Returns
    -------
    df_extremes : DataFrame
        Extreme event indicators
    """
    df = df_disasters.copy()
    
    # Create extreme event indicators
    if 'n_volcanic' in df.columns:
        df['extreme_volcano'] = (df['n_volcanic'] > 0).astype(int)
    if 'n_floods' in df.columns:
        df['extreme_flood'] = (df['n_floods'] > 0).astype(int)
    if 'n_droughts' in df.columns:
        df['extreme_drought'] = (df['n_droughts'] > 0).astype(int)
    if 'n_extreme_temp' in df.columns:
        df['extreme_temp_event'] = (df['n_extreme_temp'] > 0).astype(int)
    if 'n_storms' in df.columns:
        df['extreme_storm'] = (df['n_storms'] > 0).astype(int)
    
    # Composite indicator: any extreme event
    extreme_cols = [c for c in df.columns if c.startswith('extreme_')]
    if extreme_cols:
        df['any_extreme_event'] = df[extreme_cols].max(axis=1)
    
    print(f"\n  Created extreme event indicators:")
    print(f"    Variables: {extreme_cols}")
    if 'any_extreme_event' in df.columns:
        print(f"    Years with any extreme: {df['any_extreme_event'].sum()}")
    
    # Merge with climate data if provided
    if df_climate is not None:
        merge_cols = ['countrycode', 'year']
        if all(c in df.columns for c in merge_cols) and all(c in df_climate.columns for c in merge_cols):
            df_extremes = df_climate.merge(df, on=merge_cols, how='left')
            
            # Fill missing indicators with 0
            for col in extreme_cols + ['any_extreme_event']:
                if col in df_extremes.columns:
                    df_extremes[col] = df_extremes[col].fillna(0)
            
            print(f"    Merged with climate data: {len(df_extremes)} observations")
            return df_extremes
    
    return df


def main_load_disasters():
    """
    Main function to load and process disaster data.
    """
    print("="*80)
    print("LOADING AND PROCESSING EM-DAT DISASTER DATA")
    print("="*80)
    
    # Load raw data
    df_raw = load_emdat_disasters()
    
    # Process and create summaries
    df_processed, df_summary = process_disaster_data(df_raw, filter_year_range=True)
    
    # Create volcano dummies for robustness
    volcano_global = create_volcano_dummies(df_raw, global_series=True)
    
    # Save processed data
    if df_summary is not None:
        save_processed_data(df_summary, 'disasters_country_year.parquet',
                          "Country-year disaster summary")
    
    if volcano_global is not None:
        save_processed_data(volcano_global, 'volcano_eruptions_global.parquet',
                          "Global volcano eruption dummies")
    
    # Create extreme event indicators
    if df_summary is not None:
        df_extremes = create_extreme_event_indicators(df_summary)
        save_processed_data(df_extremes, 'disasters_extreme_indicators.parquet',
                          "Extreme event indicators from disasters")
    
    print("\n" + "="*80)
    print("DISASTER DATA PROCESSING COMPLETE")
    print("="*80)
    
    # Summary statistics
    print(f"\nDisaster Type Distribution (1960-2019):")
    if 'disaster_type' in df_raw.columns:
        disaster_counts = df_raw[df_raw['Start Year'] >= MAIN_SAMPLE_START]['disaster_type'].value_counts()
        for disaster_type, count in disaster_counts.head(10).items():
            print(f"  {disaster_type}: {count}")
    
    return {
        'raw': df_raw,
        'summary': df_summary,
        'volcano_dummies': volcano_global,
        'extreme_indicators': df_extremes if df_summary is not None else None
    }


if __name__ == "__main__":
    results = main_load_disasters()

