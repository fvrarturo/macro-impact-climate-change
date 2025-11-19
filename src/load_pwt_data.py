"""
Loader for Penn World Table (PWT) country-level data
Use this once you download PWT 10.x data
"""
import pandas as pd
import numpy as np
from pathlib import Path
from .config import DATA_RAW, MAIN_SAMPLE_START, MAIN_SAMPLE_END


def load_pwt_data(file_path=None, version='10.1'):
    """
    Load PWT country-level panel data.
    
    Parameters
    ----------
    file_path : str or Path, optional
        Path to PWT file. If None, looks in data_raw/macro/
    version : str
        PWT version (e.g., '10.1', '10.0')
    
    Returns
    -------
    df_pwt : DataFrame
        PWT country-level data
    """
    if file_path is None:
        # Try to find PWT file in multiple locations
        from .config import DATA_WORK
        
        possible_names = [
            'pwt110_data.xlsx',
            'pwt110.xlsx',
            f'pwt{version.replace(".", "")}.xlsx',
            f'pwt{version.replace(".", "")}.dta',
            f'pwt{version.replace(".", "")}.csv',
            'pwt1001.xlsx',
            'pwt1001.dta',
            'pwt1001.csv'
        ]
        
        search_paths = [
            DATA_WORK,
            DATA_RAW / 'macro',
            Path('.') / 'data',
            Path('.') / 'data_raw' / 'macro'
        ]
        
        file_path = None
        for search_path in search_paths:
            for name in possible_names:
                test_path = Path(search_path) / name
                if test_path.exists():
                    file_path = test_path
                    break
            if file_path:
                break
        
        if file_path is None:
            raise FileNotFoundError(
                f"PWT data not found. Please ensure PWT 11.0 file is saved as:\n"
                f"  {DATA_WORK / 'pwt110_data.xlsx'}\n"
                f"  OR: {DATA_RAW / 'macro' / 'pwt110_data.xlsx'}\n"
                f"\nDownload from: https://www.rug.nl/ggdc/productivity/pwt/"
            )
    
    file_path = Path(file_path)
    
    print(f"Loading PWT data from: {file_path}")
    
    # Load based on extension
    if file_path.suffix == '.xlsx':
        df = pd.read_excel(file_path)
    elif file_path.suffix == '.dta':
        import pyreadstat
        df, meta = pyreadstat.read_dta(str(file_path))
    elif file_path.suffix == '.csv':
        df = pd.read_csv(file_path)
    else:
        raise ValueError(f"Unknown file format: {file_path.suffix}")
    
    print(f"Loaded {len(df)} observations, {len(df.columns)} variables")
    
    # Standardize column names (PWT uses different names in different versions)
    # Common variations: countrycode/Country Code/iso3c, year/Year
    
    if 'countrycode' not in df.columns:
        # Try alternatives
        if 'Country Code' in df.columns:
            df = df.rename(columns={'Country Code': 'countrycode'})
        elif 'iso3c' in df.columns:
            df = df.rename(columns={'iso3c': 'countrycode'})
        elif 'code' in df.columns:
            df = df.rename(columns={'code': 'countrycode'})
    
    if 'year' not in df.columns:
        if 'Year' in df.columns:
            df = df.rename(columns={'Year': 'year'})
    
    # Create outcome variable if components available
    if 'rgdpna' in df.columns and 'pop' in df.columns:
        df['rgdppc'] = df['rgdpna'] / df['pop']
        df['lnrgdppc'] = np.log(df['rgdppc'])
        print("Created rgdppc and lnrgdppc from rgdpna and pop")
    elif 'cgdpo' in df.columns:  # Alternative PWT variable
        if 'pop' in df.columns:
            df['rgdppc'] = df['cgdpo'] / df['pop']
            df['lnrgdppc'] = np.log(df['rgdppc'])
            print("Created rgdppc from cgdpo and pop")
    
    # Filter to main sample
    if 'year' in df.columns:
        df = df[(df['year'] >= MAIN_SAMPLE_START) & 
                (df['year'] <= MAIN_SAMPLE_END)].copy()
        print(f"Filtered to sample {MAIN_SAMPLE_START}-{MAIN_SAMPLE_END}: {len(df)} observations")
    
    # Check required variables
    required = ['countrycode', 'year']
    missing = [v for v in required if v not in df.columns]
    if missing:
        raise ValueError(f"Missing required variables: {missing}")
    
    # Summary
    n_countries = df['countrycode'].nunique()
    n_years = df['year'].nunique() if 'year' in df.columns else 0
    
    print(f"\nPWT Data Summary:")
    print(f"  Countries: {n_countries}")
    print(f"  Years: {n_years}")
    print(f"  Total observations: {len(df)}")
    
    if 'lnrgdppc' in df.columns:
        valid_gdp = df['lnrgdppc'].notna().sum()
        print(f"  Valid GDP observations: {valid_gdp}")
    
    return df


def prepare_pwt_for_panel(df_pwt):
    """
    Prepare PWT data for panel local projections.
    
    Adds growth rates and ensures proper formatting.
    """
    df = df_pwt.copy()
    
    # Sort by country and year
    df = df.sort_values(['countrycode', 'year']).reset_index(drop=True)
    
    # Create GDP growth rate by country
    if 'lnrgdppc' in df.columns:
        df['dlnrgdppc'] = df.groupby('countrycode')['lnrgdppc'].diff()
    
    return df


if __name__ == "__main__":
    # Test loading
    try:
        df = load_pwt_data()
        print("\nPWT data loaded successfully!")
        print(f"Columns: {list(df.columns)}")
    except FileNotFoundError as e:
        print(f"\n{e}")

