"""
Simplified country aggregation using regionmask or manual country definitions

This version doesn't require shapefiles and works faster.
"""
import xarray as xr
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

try:
    import regionmask
    HAS_REGIONMASK = True
except ImportError:
    HAS_REGIONMASK = False
    print("Note: regionmask not installed. Install for country aggregation: pip install regionmask")


def aggregate_with_regionmask(ds, var_name='tmx'):
    """
    Aggregate using regionmask library (easiest method).
    
    regionmask has country boundaries built-in, so no shapefiles needed!
    """
    if not HAS_REGIONMASK:
        raise ImportError(
            "regionmask required. Install: pip install regionmask\n"
            "This library has country boundaries built-in!"
        )
    
    import regionmask
    
    print("Using regionmask for country aggregation...")
    
    # Load countries from regionmask (built-in)
    # Try new API first, fallback to old
    try:
        countries = regionmask.defined_regions.natural_earth_v5_0_0.countries_110
    except AttributeError:
        try:
            countries = regionmask.defined_regions.natural_earth_v4_1_0.countries_110
        except AttributeError:
            # Fallback to old API
            countries = regionmask.defined_regions.natural_earth.countries_110
    print(f"Loaded {len(countries)} countries")
    
    # Create mask (2D mask - simpler than 3D)
    print("Creating country mask from grid...")
    try:
        # Use 2D mask (lat, lon) - simpler
        mask = countries.mask(ds)
        print(f"Created 2D mask: shape {mask.shape}")
    except Exception as e:
        print(f"2D mask failed: {e}, trying 3D mask...")
        # Fallback to 3D mask
        mask_3d = countries.mask_3D(ds)
        # Convert 3D to 2D by taking first region or combining
        mask = mask_3d.isel(region=0) if mask_3d.ndim == 3 else mask_3d
    
    # Get data variable
    data = ds[var_name]  # xarray DataArray
    
    # Aggregate by country - use manual method (more reliable)
    print("Aggregating data by country...")
    
    # Get mask and data as numpy arrays
    mask_values = mask.values  # Shape: (lat, lon) or (lat, lon, time)
    data_values = data.values  # Shape: (time, lat, lon)
    times = pd.to_datetime(data.time.values)
    
    # Handle 3D mask if needed
    if mask_values.ndim == 3:
        # Take first time slice or average
        mask_values = mask_values[0, :, :]
    
    # Ensure mask is 2D
    if mask_values.ndim != 2:
        raise ValueError(f"Unexpected mask dimensions: {mask_values.shape}")
    
    # Get unique region IDs (countries)
    unique_regions = np.unique(mask_values[~np.isnan(mask_values)])
    print(f"Found {len(unique_regions)} countries in mask")
    
    # Get country codes
    country_codes = countries.abbrevs if hasattr(countries, 'abbrevs') else countries.names
    
    results = []
    
    for region_id in unique_regions:
        if np.isnan(region_id) or region_id < 0:
            continue
        
        region_id_int = int(region_id)
        
        # Check bounds
        if region_id_int >= len(country_codes):
            print(f"Warning: region_id {region_id_int} >= {len(country_codes)} countries, skipping")
            continue
        
        country_code = country_codes[region_id_int]
        
        # Find grid cells for this country
        country_mask = (mask_values == region_id)
        n_cells = country_mask.sum()
        
        if n_cells == 0:
            continue
        
        # Aggregate over time for this country
        for t, time in enumerate(times):
            monthly_data = data_values[t, :, :]
            country_values = monthly_data[country_mask]
            country_values = country_values[~np.isnan(country_values)]
            
            if len(country_values) > 0:
                results.append({
                    'countrycode': country_code,
                    'year': time.year,
                    'month': time.month,
                    var_name: float(np.mean(country_values))
                })
        
        if (len(results) % 10000) == 0 and len(results) > 0:
            print(f"  Processed {len(results):,} observations so far...")
    
    df = pd.DataFrame(results)
    
    if len(df) > 0:
        print(f"Aggregated to {len(df)} country-month observations")
        print(f"Countries: {df['countrycode'].nunique()}")
    else:
        raise ValueError("No data aggregated - check mask creation")
    
    return df


def aggregate_quick_global(ds, var_name):
    """
    Quick global average (no country breakdown).
    Useful for initial processing or if you only need global data.
    """
    print("Computing global monthly averages...")
    
    data = ds[var_name].values  # Shape: (time, lat, lon)
    times = pd.to_datetime(ds.time.values)
    
    # Latitude weights (for proper area weighting)
    lats = ds.lat.values
    lat_weights = np.cos(np.deg2rad(lats))
    lat_weights = lat_weights / lat_weights.sum()
    lat_weights = lat_weights[:, np.newaxis]  # Shape: (lat, 1)
    
    results = []
    
    for i, time in enumerate(times):
        monthly_data = data[i, :, :]  # Shape: (lat, lon)
        
        # Weighted mean (proper area weighting)
        valid_mask = ~np.isnan(monthly_data)
        if valid_mask.sum() > 0:
            weights = lat_weights * valid_mask
            global_mean = np.nansum(monthly_data * weights) / np.nansum(weights)
        else:
            global_mean = np.nan
        
        results.append({
            'year': time.year,
            'month': time.month,
            var_name: global_mean
        })
    
    df = pd.DataFrame(results)
    
    print(f"Created {len(df)} monthly global averages")
    
    return df


def process_netcdf_optimized(file_path, output_path=None, use_countries=True):
    """
    Optimized processing with options for country vs global aggregation.
    """
    file_path = Path(file_path)
    
    print(f"\n{'='*60}")
    print(f"Processing: {file_path.name}")
    print(f"{'='*60}")
    print(f"File size: {file_path.stat().st_size / 1e9:.2f} GB")
    
    # Load with chunking for memory efficiency (if dask available)
    try:
        import dask
        print("Loading NetCDF (chunked for memory efficiency)...")
        ds = xr.open_dataset(file_path, chunks={'time': 50})
    except ImportError:
        print("Loading NetCDF (no chunking - dask not available)...")
        ds = xr.open_dataset(file_path)
    
    # Identify main variable (skip metadata variables)
    var_name = None
    skip_vars = ['stn', 'cnt', 'time_bnds', 'lat_bnds', 'lon_bnds', 'climatology_bounds']
    
    # Try common variable names first
    common_names = ['tmp', 'tmx', 'tmn', 'temp', 'temperature', 
                   'dtr', 'cld', 'pre', 'precipitation', 'precip',
                   'tmp_max', 'tmp_min', 'tmp_mean',
                   'wet', 'pet', 'evapotranspiration', 'evap']
    
    for v in common_names:
        if v in ds.data_vars:
            var_name = v
            break
    
    # If not found, use first non-metadata variable
    if var_name is None:
        data_vars = [v for v in ds.data_vars if v not in skip_vars]
        if len(data_vars) > 0:
            var_name = data_vars[0]
        else:
            var_name = list(ds.data_vars)[0]
    
    print(f"Variable: {var_name}")
    print(f"Time steps: {len(ds.time)} ({ds.time.values[0]} to {ds.time.values[-1]})")
    
    # Aggregate
    if use_countries and HAS_REGIONMASK:
        try:
            df = aggregate_with_regionmask(ds, var_name)
        except Exception as e:
            print(f"Country aggregation failed: {e}")
            print("Falling back to global aggregation...")
            df = aggregate_quick_global(ds, var_name)
    else:
        df = aggregate_quick_global(ds, var_name)
    
    # Save
    if output_path is None:
        suffix = '_countries' if 'countrycode' in df.columns else '_global'
        output_path = Path('data_work') / f"{file_path.stem}{suffix}.parquet"
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    df.to_parquet(output_path, index=False, compression='snappy')
    
    original_size = file_path.stat().st_size / 1e9
    new_size = output_path.stat().st_size / 1e6
    
    print(f"\n✓ Saved: {output_path}")
    print(f"  Size: {original_size:.2f} GB → {new_size:.2f} MB")
    print(f"  Reduction: {original_size * 1000 / new_size:.0f}x smaller!")
    
    ds.close()
    
    return df


if __name__ == "__main__":
    # Example usage
    from .config import DATA_RAW
    test_file = Path('data') / 'temp_max.nc'
    if test_file.exists():
        df = process_netcdf_optimized(test_file, use_countries=True)

