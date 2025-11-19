"""
Time-Series Local Projections
Bilal & Känzig (2024) - Section 4

Estimates IRFs for world GDP per capita response to global temperature shock.

Model: y_{t+h} − y_{t−1} = α_h + θ_h * T_shock_t + x'_t β_h + ε_{t+h}

Horizons: h = 0, ..., 10
Inference: HAC standard errors, wild bootstrap
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from statsmodels.regression.linear_model import OLS
from scipy.stats import norm

from .config import (
    HORIZON_MAX, SHOCK_LAGS, GDP_LAGS, CI_68, CI_90, 
    RANDOM_SEED, DATA_WORK, OUTPUT, FIGURES, TABLES
)
from .utils import compute_hac_se, wild_bootstrap
from .data_loader import load_processed_data, save_processed_data

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def build_controls_baseline(df, shock_var):
    """
    Build baseline control set: 2 lags of GDP growth, recession dummies L(0/2).
    
    Note: Shock lags are now included in the main regression (not here).
    
    Parameters
    ----------
    df : DataFrame
        Time-series data
    shock_var : str
        Name of shock variable (not used here, but kept for compatibility)
    
    Returns
    -------
    controls : DataFrame
        Control variables
    """
    controls = pd.DataFrame(index=df.index)
    
    # GDP growth lags: L(1/2).dlnrgdppc_world
    if 'dlnrgdppc_world' in df.columns:
        for lag in range(1, GDP_LAGS + 1):
            controls[f'gdp_growth_lag{lag}'] = df['dlnrgdppc_world'].shift(lag)
    
    # Recession dummies: L(0/2).recessiondates
    if 'recessiondates' in df.columns:
        for lag in range(0, 3):  # Lags 0, 1, 2
            if lag == 0:
                controls['recessiondates_lag0'] = df['recessiondates']
            else:
                controls[f'recessiondates_lag{lag}'] = df['recessiondates'].shift(lag)
    
    return controls


def build_controls_expanded(df, shock_var):
    """
    Build expanded control set: baseline + oil price + US treasury rate.
    
    Parameters
    ----------
    df : DataFrame
        Time-series data
    shock_var : str
        Name of shock variable
    
    Returns
    -------
    controls : DataFrame
        Expanded control variables
    """
    controls = build_controls_baseline(df, shock_var)
    
    # Oil price lags (if available)
    if 'dlnpoil_wti' in df.columns:
        for lag in range(1, 3):  # 2 lags
            controls[f'oil_lag{lag}'] = df['dlnpoil_wti'].shift(lag)
    
    # Treasury rate lags (if available)
    if 'treasury1y' in df.columns:
        for lag in range(1, 3):  # 2 lags
            controls[f'treasury_lag{lag}'] = df['treasury1y'].shift(lag)
    
    return controls


def build_controls_minimal(df, shock_var):
    """
    Build minimal control set: only 2 lags of GDP growth and shock.
    """
    return build_controls_baseline(df, shock_var)


def estimate_lp_horizon(df, outcome_var, shock_var, horizon, controls_df, 
                        inference='hac', use_wild_bootstrap=False):
    """
    Estimate local projection for a single horizon.
    
    Model: y_{t+h} − y_{t−1} = α + θ_0*shock_t + θ_1*shock_{t-1} + θ_2*shock_{t-2} + X_t'β + ε_{t+h}
    
    Parameters
    ----------
    df : DataFrame
        Time-series data
    outcome_var : str
        Outcome variable (e.g., 'lnrgdppc_world')
    shock_var : str
        Shock variable
    horizon : int
        Forecast horizon h
    controls_df : DataFrame
        Control variables
    inference : str
        Inference method ('hac' or 'ols')
    use_wild_bootstrap : bool
        Whether to use wild bootstrap for SEs
    
    Returns
    -------
    result : dict
        Estimation results (coefficient for shock_t only)
    """
    # Create dependent variable: cumulative change from t-1 to t+h
    if outcome_var in df.columns:
        y_base = df[outcome_var].shift(1)  # y_{t-1}
        y_future = df[outcome_var].shift(-horizon)  # y_{t+h}
        y = y_future - y_base  # y_{t+h} - y_{t-1}
    else:
        raise ValueError(f"Outcome variable {outcome_var} not found")
    
    # Prepare regressors
    X_list = []
    
    # Shock with lags: L(0/2).shock = shock_t, shock_{t-1}, shock_{t-2}
    if shock_var in df.columns:
        shock = df[shock_var]
        X_list.append(('shock', shock))  # Lag 0 (contemporaneous)
        X_list.append(('shock_lag1', shock.shift(1)))  # Lag 1
        X_list.append(('shock_lag2', shock.shift(2)))  # Lag 2
    else:
        raise ValueError(f"Shock variable {shock_var} not found")
    
    # Controls
    for col in controls_df.columns:
        X_list.append((col, controls_df[col]))
    
    # Stack into design matrix
    X_data = []
    X_names = []
    valid_idx = pd.Series(True, index=df.index)
    
    for name, series in X_list:
        X_data.append(series.values)
        X_names.append(name)
        valid_idx = valid_idx & series.notna()
    
    # Also need valid outcome
    valid_idx = valid_idx & y.notna()
    
    # Extract valid observations
    y_valid = y[valid_idx].values
    X_valid = np.column_stack([x[valid_idx.values] for x in X_data])
    
    # Add constant
    X_valid = np.column_stack([np.ones(len(y_valid)), X_valid])
    X_names = ['const'] + X_names
    
    if len(y_valid) < 20:
        return {
            'horizon': horizon,
            'coef': np.nan,
            'se': np.nan,
            'se_bootstrap': np.nan,
            'ci68_lower': np.nan,
            'ci68_upper': np.nan,
            'ci90_lower': np.nan,
            'ci90_upper': np.nan,
            'n_obs': len(y_valid),
            'valid': False
        }
    
        # Estimate OLS
    try:
        model = OLS(y_valid, X_valid).fit(cov_type='HC0' if inference == 'hac' else 'nonrobust')
        
        # Shock is first variable after constant (contemporaneous shock_t)
        # Note: shock_lag1 and shock_lag2 are also included but we only report shock_t
        shock_idx = 1
        coef = model.params[shock_idx]
        se_ols = model.bse[shock_idx]
        
        # HAC standard error
        if inference == 'hac':
            residuals = model.resid
            se_hac = compute_hac_se(residuals.reshape(-1, 1), max_lags=4)
            se = se_hac if not np.isnan(se_hac) else se_ols
        else:
            se = se_ols
        
        # Wild bootstrap (optional)
        se_boot = np.nan
        if use_wild_bootstrap:
            se_boot, ci_boot_lower, ci_boot_upper = wild_bootstrap(
                y_valid, X_valid, shock_idx, n_bootstrap=1000, seed=RANDOM_SEED
            )
        
        # Confidence intervals
        z_68 = norm.ppf(1 - CI_68/2)
        z_90 = norm.ppf(1 - CI_90/2)
        
        ci68_lower = coef - z_68 * se
        ci68_upper = coef + z_68 * se
        ci90_lower = coef - z_90 * se
        ci90_upper = coef + z_90 * se
        
        result = {
            'horizon': horizon,
            'coef': coef,
            'se': se,
            'se_bootstrap': se_boot,
            'ci68_lower': ci68_lower,
            'ci68_upper': ci68_upper,
            'ci90_lower': ci90_lower,
            'ci90_upper': ci90_upper,
            'n_obs': len(y_valid),
            'valid': True
        }
        
        return result
        
    except Exception as e:
        print(f"Error estimating horizon {horizon}: {e}")
        return {
            'horizon': horizon,
            'coef': np.nan,
            'se': np.nan,
            'se_bootstrap': np.nan,
            'ci68_lower': np.nan,
            'ci68_upper': np.nan,
            'ci90_lower': np.nan,
            'ci90_upper': np.nan,
            'n_obs': 0,
            'valid': False
        }


def estimate_full_irf(df, outcome_var, shock_var, controls_df, 
                      inference='hac', use_wild_bootstrap=False):
    """
    Estimate full IRF (all horizons 0 to HORIZON_MAX).
    
    Parameters
    ----------
    df : DataFrame
        Time-series data
    outcome_var : str
        Outcome variable
    shock_var : str
        Shock variable
    controls_df : DataFrame
        Control variables
    inference : str
        Inference method
    use_wild_bootstrap : bool
        Whether to use wild bootstrap
    
    Returns
    -------
    irf_df : DataFrame
        IRF results for all horizons
    """
    print(f"\nEstimating IRF: {outcome_var} ~ {shock_var}")
    print(f"Horizons: 0 to {HORIZON_MAX}")
    print(f"Inference: {inference}")
    if use_wild_bootstrap:
        print("Using wild bootstrap for SEs")
    
    results = []
    
    for h in range(0, HORIZON_MAX + 1):
        result = estimate_lp_horizon(
            df, outcome_var, shock_var, h, controls_df,
            inference=inference, use_wild_bootstrap=use_wild_bootstrap
        )
        results.append(result)
        
        if result['valid']:
            print(f"  h={h:2d}: θ = {result['coef']:7.4f} (SE = {result['se']:.4f}, "
                  f"CI90 = [{result['ci90_lower']:.4f}, {result['ci90_upper']:.4f}])")
    
    irf_df = pd.DataFrame(results)
    
    return irf_df


def plot_irf(irf_df, shock_name="Temperature Shock", outcome_name="World GDP per capita",
             save_path=None, show=True):
    """
    Plot IRF with confidence bands.
    
    Parameters
    ----------
    irf_df : DataFrame
        IRF results
    shock_name : str
        Name of shock for title
    outcome_name : str
        Name of outcome for y-label
    save_path : Path, optional
        Path to save figure
    show : bool
        Whether to display figure
    """
    valid_irf = irf_df[irf_df['valid']].copy()
    
    if len(valid_irf) == 0:
        print("No valid IRF points to plot")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    horizons = valid_irf['horizon'].values
    # Convert to percentages (multiply by 100)
    coefs = valid_irf['coef'].values * 100
    ci90_lower = valid_irf['ci90_lower'].values * 100
    ci90_upper = valid_irf['ci90_upper'].values * 100
    ci68_lower = valid_irf['ci68_lower'].values * 100
    ci68_upper = valid_irf['ci68_upper'].values * 100
    
    # Plot confidence bands
    ax.fill_between(horizons, ci90_lower, ci90_upper, 
                    alpha=0.2, color='blue', label='90% CI')
    ax.fill_between(horizons, ci68_lower, ci68_upper, 
                    alpha=0.3, color='blue', label='68% CI')
    
    # Plot point estimates
    ax.plot(horizons, coefs, 'o-', color='darkblue', linewidth=2, 
            markersize=8, label='Point estimate')
    
    # Zero line
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    ax.set_xlabel('Horizon (years)', fontsize=12)
    ax.set_ylabel(f'Response of {outcome_name}\n(Cumulative % change)', fontsize=12)
    ax.set_title(f'Impulse Response: {outcome_name} to {shock_name}', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved IRF plot to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def run_time_series_analysis(shock_var='gtmp_area_weighted_dtfe2s', 
                             control_spec='baseline'):
    """
    Run complete time-series local projection analysis.
    
    Parameters
    ----------
    shock_var : str
        Shock variable to use
    control_spec : str
        Control specification ('baseline', 'expanded', 'minimal')
    
    Returns
    -------
    results : dict
        Analysis results
    """
    print("="*80)
    print("TIME-SERIES LOCAL PROJECTIONS")
    print("Bilal & Känzig (2024) - Section 4")
    print("="*80)
    
    # Load time-series data
    ts_file = DATA_WORK / "timeseries_world.parquet"
    if not ts_file.exists():
        raise FileNotFoundError(f"Time-series data not found: {ts_file}")
    
    print(f"\nLoading data from: {ts_file}")
    df = pd.read_parquet(ts_file)
    df = df.set_index('year')
    
    print(f"  Years: {df.index.min():.0f} - {df.index.max():.0f}")
    print(f"  Observations: {len(df)}")
    
    # Check variables
    outcome_var = 'lnrgdppc_world'
    if outcome_var not in df.columns:
        raise ValueError(f"Outcome variable {outcome_var} not found")
    
    if shock_var not in df.columns:
        print(f"  ⚠ Shock variable {shock_var} not found, checking alternatives...")
        shock_vars = [c for c in df.columns if 'dtfe' in c or 'shock' in c.lower()]
        if shock_vars:
            shock_var = shock_vars[0]
            print(f"  Using: {shock_var}")
        else:
            raise ValueError("No shock variable found")
    
    # Build controls
    print(f"\nBuilding controls: {control_spec}")
    if control_spec == 'baseline':
        controls = build_controls_baseline(df, shock_var)
    elif control_spec == 'expanded':
        controls = build_controls_expanded(df, shock_var)
    elif control_spec == 'minimal':
        controls = build_controls_minimal(df, shock_var)
    else:
        raise ValueError(f"Unknown control spec: {control_spec}")
    
    print(f"  Control variables: {list(controls.columns)}")
    
    # Estimate IRF
    print(f"\nEstimating IRF...")
    irf = estimate_full_irf(
        df, outcome_var, shock_var, controls,
        inference='hac', use_wild_bootstrap=False
    )
    
    # Summary statistics
    print(f"\n{'='*80}")
    print("IRF SUMMARY")
    print(f"{'='*80}")
    peak_idx = irf['coef'].idxmin() if len(irf) > 0 else None
    if peak_idx is not None and not pd.isna(peak_idx):
        peak_h = int(irf.loc[peak_idx, 'horizon'])
        peak_effect = irf.loc[peak_idx, 'coef']
        print(f"Peak effect at horizon {peak_h}: {peak_effect:.2%}")
        print(f"  (90% CI: [{irf.loc[peak_idx, 'ci90_lower']:.2%}, "
              f"{irf.loc[peak_idx, 'ci90_upper']:.2%}])")
    
    # Plot IRF
    print(f"\nGenerating IRF plot...")
    fig_path = FIGURES / "figure3_timeseries_irf_baseline.png"
    plot_irf(irf, shock_name="Global Temperature Shock", 
             outcome_name="World GDP per capita",
             save_path=fig_path, show=False)
    
    # Save results
    results_path = DATA_WORK / f"irf_timeseries_{control_spec}.parquet"
    save_processed_data(irf, results_path.name, 
                      f"Time-series IRF ({control_spec} controls)")
    
    # Create summary table
    summary_table = irf[['horizon', 'coef', 'se', 'ci90_lower', 'ci90_upper']].copy()
    summary_table['coef_pct'] = summary_table['coef'] * 100
    summary_table['ci90_lower_pct'] = summary_table['ci90_lower'] * 100
    summary_table['ci90_upper_pct'] = summary_table['ci90_upper'] * 100
    
    table_path = TABLES / f"table_timeseries_irf_{control_spec}.csv"
    summary_table.to_csv(table_path, index=False)
    print(f"Saved summary table to: {table_path}")
    
    return {
        'irf': irf,
        'shock_var': shock_var,
        'outcome_var': outcome_var,
        'control_spec': control_spec,
        'n_obs': len(df),
        'years': (df.index.min(), df.index.max())
    }


def main():
    """Main function to run time-series analysis."""
    # Baseline specification
    results_baseline = run_time_series_analysis(
        shock_var='gtmp_area_weighted_dtfe2s',
        control_spec='baseline'
    )
    
    print("\n" + "="*80)
    print("TIME-SERIES ANALYSIS COMPLETE")
    print("="*80)
    
    return results_baseline


if __name__ == "__main__":
    results = main()

