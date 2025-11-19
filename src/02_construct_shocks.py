"""
Construct global temperature shock series
Bilal & Känzig (2024) - Section 3

This module constructs the main shock series and alternative specifications.

IMPORTANT: For exact replication of Bilal & Känzig (2024), this module
prioritizes using micc_data.dta which contains pre-computed shocks that match
the Stata analysis. See DATA_COMPARISON_ANALYSIS.md for details on why
micc_data should be used for replication.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from .config import (DATA_WORK, DATA_ORIGINAL, MAIN_SAMPLE_START, MAIN_SAMPLE_END,
                    SHOCK_HORIZON, SHOCK_LAGS, CLIMATOLOGY_START, CLIMATOLOGY_END)
from .utils import (forecast_error_shock, hp_filter_one_sided, 
                   summarize_shock_series)
from .data_loader import load_micc_data, save_processed_data


def construct_shock_baseline(temp_series, h=2, p=2, name="baseline"):
    """
    Construct baseline h-step ahead forecast error shock.
    
    Parameters
    ----------
    temp_series : array-like
        Temperature series
    h : int
        Forecast horizon (default: 2)
    p : int
        Number of lags (default: 2)
    name : str
        Name for the shock
    
    Returns
    -------
    shock : ndarray
        Forecast error shock series
    """
    print(f"\nConstructing {name} shock (h={h}, p={p})...")
    shock = forecast_error_shock(temp_series, h=h, p=p)
    summarize_shock_series(shock, name=f"{name} (h={h})")
    return shock


def construct_shock_h1(temp_series, p=2):
    """Construct 1-step ahead forecast error shock (alternative)."""
    return construct_shock_baseline(temp_series, h=1, p=p, name="h1_forecast_error")


def construct_shock_hp_filter(temp_series, lambda_param=100):
    """
    Construct shock using one-sided HP filter residual.
    
    Parameters
    ----------
    temp_series : array-like
        Temperature series
    lambda_param : float
        HP filter smoothing parameter
    
    Returns
    -------
    shock : ndarray
        HP filter cycle component (shock)
    """
    print(f"\nConstructing HP filter shock (lambda={lambda_param})...")
    trend, cycle = hp_filter_one_sided(temp_series, lambda_param=lambda_param)
    summarize_shock_series(cycle, name="HP_filter")
    return cycle


def construct_shock_lp_one_step(temp_series, p=4):
    """
    Construct shock using one-step local projection with p lags of ΔTemp.
    
    This estimates: ΔT_t = α + β_1*ΔT_{t-1} + ... + β_p*ΔT_{t-p} + shock_t
    and uses the residual as the shock.
    
    Parameters
    ----------
    temp_series : array-like
        Temperature series
    p : int
        Number of lags of temperature changes
    
    Returns
    -------
    shock : ndarray
        Residual from LP regression
    """
    from statsmodels.regression.linear_model import OLS
    
    print(f"\nConstructing LP one-step shock (p={p} lags of ΔT)...")
    
    temp = np.asarray(temp_series)
    n = len(temp)
    
    # Compute temperature changes
    # dtemp[i] = temp[i+1] - temp[i], so dtemp has length n-1
    dtemp = np.diff(temp)
    shock = np.full(n, np.nan)
    
    # For each time t (in dtemp array), forecast dtemp[t] using lags
    # We need at least p+1 observations of dtemp to start
    
    for t in range(p, len(dtemp)):  # t is index in dtemp array
        try:
            # y = dtemp[t] (what we want to forecast)
            # Use lags dtemp[t-1], dtemp[t-2], ..., dtemp[t-p] to forecast
            # Build regression using data up to t-1 (one-sided)
            
            # Use expanding window: use all available data up to t-1
            # Need at least p observations to estimate p lags
            min_window_size = p + 1  # Need p lags + at least one observation to estimate
            
            if t < min_window_size:
                shock[t+1] = np.nan  # t+1 because shock array is same length as temp
                continue
            
            # Build regression matrix using data from index p to t-1
            y_vec = []
            X_rows = []
            
            # Use observations from p to t-1 (need p lags before each)
            for i in range(p, t):
                if i >= len(dtemp):
                    break
                y_val = dtemp[i]
                X_row = [1.0]  # constant
                # Add p lags: dtemp[i-1], dtemp[i-2], ..., dtemp[i-p]
                for lag in range(1, p + 1):
                    if i - lag >= 0:
                        X_row.append(dtemp[i - lag])
                    else:
                        X_row.append(0.0)
                
                y_vec.append(y_val)
                X_rows.append(X_row)
            
            if len(y_vec) < 2:  # Need at least 2 observations for regression
                shock[t+1] = np.nan
                continue
            
            # Fit regression
            y_arr = np.array(y_vec)
            X_arr = np.array(X_rows)
            
            # X_arr should have shape (n_obs, p+1) where p+1 = constant + p lags
            if X_arr.shape[1] != p + 1:
                # Trim or pad if needed
                if X_arr.shape[1] > p + 1:
                    X_arr = X_arr[:, :p+1]
                elif X_arr.shape[1] < p + 1:
                    # Pad with zeros
                    padding = np.zeros((X_arr.shape[0], p + 1 - X_arr.shape[1]))
                    X_arr = np.column_stack([X_arr, padding])
            
            model = OLS(y_arr, X_arr).fit()
            
            # Forecast dtemp[t] using lags dtemp[t-1], ..., dtemp[t-p]
            X_forecast = [1.0]  # constant
            for lag in range(1, p + 1):
                if t - lag >= 0:
                    X_forecast.append(dtemp[t - lag])
                else:
                    X_forecast.append(0.0)
            
            X_forecast_arr = np.array([X_forecast])
            if X_forecast_arr.shape[1] != X_arr.shape[1]:
                # Adjust dimensions
                if X_forecast_arr.shape[1] < X_arr.shape[1]:
                    padding = np.zeros((1, X_arr.shape[1] - X_forecast_arr.shape[1]))
                    X_forecast_arr = np.column_stack([X_forecast_arr, padding])
                else:
                    X_forecast_arr = X_forecast_arr[:, :X_arr.shape[1]]
            
            forecast = model.predict(X_forecast_arr)[0]
            actual = dtemp[t]
            
            # Shock is forecast error
            shock[t+1] = actual - forecast  # t+1 because shock array is same length as temp
            
        except Exception as e:
            shock[t+1] = np.nan
    
    summarize_shock_series(shock, name=f"LP_one_step_p{p}")
    return shock


def construct_all_shock_variants(df_ts, temp_var='gtmp_bkly_aw', use_micc_data=True):
    """
    Construct all shock variants for sensitivity analysis.
    
    Per DATA_COMPARISON_ANALYSIS.md, this function prioritizes pre-computed
    shocks from micc_data.dta for exact replication. Only constructs shocks
    if they don't exist in the data.
    
    Parameters
    ----------
    df_ts : DataFrame
        Time-series data with temperature variable
    temp_var : str
        Name of temperature variable (default: 'gtmp_bkly_aw')
    use_micc_data : bool
        If True, prioritize pre-computed shocks from micc_data.dta
        (default: True, recommended for replication)
    
    Returns
    -------
    df_shocks : DataFrame
        DataFrame with all shock variants
    """
    print("\n" + "="*60)
    print("CONSTRUCTING ALL TEMPERATURE SHOCK VARIANTS")
    print("="*60)
    
    if use_micc_data:
        print("\n[PRIORITY] Using micc_data.dta for exact replication")
        print("  (See DATA_COMPARISON_ANALYSIS.md for details)")
    
    temp = df_ts[temp_var].values
    
    # Check if shocks already exist in data (pre-computed from micc_data)
    # These are the exact shocks used in Stata analysis
    shock_var_dtfe2s = f'{temp_var}_dtfe2s'
    shock_var_dtfe1s = f'{temp_var}_dtfe1s'
    
    if shock_var_dtfe2s in df_ts.columns:
        print(f"\n✓ Using pre-computed shock from micc_data: {shock_var_dtfe2s}")
        print(f"  (This matches Stata analysis exactly)")
        shock_fe2s = df_ts[shock_var_dtfe2s].values
    else:
        print(f"\n⚠ {shock_var_dtfe2s} not found in data. Constructing new shock...")
        print(f"  (This may not match Stata exactly - check micc_data.dta availability)")
        shock_fe2s = construct_shock_baseline(temp, h=2, p=2, name="FE2S")
    
    if shock_var_dtfe1s in df_ts.columns:
        print(f"\n✓ Using pre-computed shock from micc_data: {shock_var_dtfe1s}")
        print(f"  (This matches Stata analysis exactly)")
        shock_fe1s = df_ts[shock_var_dtfe1s].values
    else:
        print(f"\n⚠ {shock_var_dtfe1s} not found in data. Constructing new shock...")
        print(f"  (This may not match Stata exactly - check micc_data.dta availability)")
        shock_fe1s = construct_shock_h1(temp, p=2)
    
    # Alternative constructions (always computed, not in micc_data)
    print(f"\nConstructing alternative shock variants...")
    shock_hp = construct_shock_hp_filter(temp, lambda_param=100)
    shock_lp = construct_shock_lp_one_step(temp, p=4)
    
    # Create DataFrame
    df_shocks = pd.DataFrame({
        'year': df_ts.index.values,
        shock_var_dtfe2s: shock_fe2s,
        shock_var_dtfe1s: shock_fe1s,
        f'{temp_var}_dthp': shock_hp,
        f'{temp_var}_dtlp': shock_lp
    })
    
    # Align index
    df_shocks = df_shocks.set_index('year')
    
    print("\n" + "="*60)
    print("SHOCK CONSTRUCTION COMPLETE")
    print("="*60)
    
    return df_shocks


def main_construct_shocks(use_micc_data=True):
    """
    Main function to construct and save all shock series.
    
    Per DATA_COMPARISON_ANALYSIS.md Option 1, this function prioritizes
    micc_data.dta for exact replication. It loads micc_data.dta and uses
    pre-computed shocks that match the Stata analysis exactly.
    
    Parameters
    ----------
    use_micc_data : bool
        If True (default), load micc_data.dta and use pre-computed shocks.
        This is recommended for exact replication. If False, constructs
        shocks from scratch (may not match Stata exactly).
    
    Returns
    -------
    df_shocks : DataFrame
        DataFrame with all shock variants
    """
    print("\n" + "="*80)
    print("CONSTRUCTING TEMPERATURE SHOCKS")
    print("="*80)
    
    # Check if micc_data.dta exists
    micc_file = DATA_ORIGINAL / "micc_data.dta"
    
    if use_micc_data and micc_file.exists():
        print(f"\n[PRIORITY] Loading micc_data.dta for exact replication")
        print(f"  File: {micc_file}")
        print(f"  (See DATA_COMPARISON_ANALYSIS.md for why this is recommended)")
        
        try:
            df, meta = load_micc_data()
            df_ts = df.set_index('year')
            
            # Verify temperature variable exists
            temp_var = 'gtmp_bkly_aw'
            if temp_var not in df_ts.columns:
                raise ValueError(f"Temperature variable '{temp_var}' not found in micc_data.dta")
            
            print(f"\n✓ Successfully loaded micc_data.dta")
            print(f"  Years: {df_ts.index.min():.0f} - {df_ts.index.max():.0f}")
            print(f"  Temperature variable: {temp_var}")
            
            # Check for pre-computed shocks
            shock_var_dtfe2s = f'{temp_var}_dtfe2s'
            shock_var_dtfe1s = f'{temp_var}_dtfe1s'
            
            if shock_var_dtfe2s in df_ts.columns:
                print(f"  ✓ Pre-computed shock found: {shock_var_dtfe2s}")
            else:
                print(f"  ⚠ Pre-computed shock missing: {shock_var_dtfe2s}")
            
            if shock_var_dtfe1s in df_ts.columns:
                print(f"  ✓ Pre-computed shock found: {shock_var_dtfe1s}")
            else:
                print(f"  ⚠ Pre-computed shock missing: {shock_var_dtfe1s}")
            
        except Exception as e:
            print(f"\n⚠ Error loading micc_data.dta: {e}")
            print(f"  Falling back to constructing shocks from scratch")
            use_micc_data = False
    
    elif use_micc_data and not micc_file.exists():
        print(f"\n⚠ micc_data.dta not found at: {micc_file}")
        print(f"  This file is recommended for exact replication.")
        print(f"  Constructing shocks from alternative data source...")
        use_micc_data = False
    
    if not use_micc_data:
        # Load alternative data source (e.g., from temperature_global.parquet)
        print(f"\n[ALTERNATIVE] Constructing shocks from alternative data source")
        temp_file = DATA_WORK / "temperature_global.parquet"
        
        if temp_file.exists():
            df_temp = pd.read_parquet(temp_file)
            df_ts = df_temp.set_index('year')
            temp_var = 'gtmp_bkly_aw'
            
            if temp_var not in df_ts.columns:
                # Try other common names
                temp_vars = [c for c in df_ts.columns if 'temp' in c.lower() or 'gtmp' in c.lower()]
                if temp_vars:
                    temp_var = temp_vars[0]
                    print(f"  Using temperature variable: {temp_var}")
                else:
                    raise ValueError("No temperature variable found in alternative data")
            
            print(f"  Loaded from: {temp_file}")
        else:
            raise FileNotFoundError(
                f"Neither micc_data.dta nor {temp_file} found. "
                f"Please ensure micc_data.dta exists at {micc_file} for exact replication."
            )
    
    # Construct shocks (will use pre-computed if available in df_ts)
    df_shocks = construct_all_shock_variants(df_ts, temp_var=temp_var, use_micc_data=use_micc_data)
    
    # Save
    save_processed_data(df_shocks.reset_index(), 
                      'shocks_global_temperature.parquet',
                      "Global temperature shocks (all variants)")
    
    print(f"\n✓ Shocks saved to: {DATA_WORK / 'shocks_global_temperature.parquet'}")
    
    return df_shocks


if __name__ == "__main__":
    df_shocks = main_construct_shocks()

