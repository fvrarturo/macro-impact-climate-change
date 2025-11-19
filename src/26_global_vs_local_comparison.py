"""
Global vs Local Comparison
Extension of Bilal & Känzig (2024)

Compares global temperature model (B&K baseline) with aggregated local model.
Per Extension Section 5-6: Testing whether local shocks explain GDP as well/better.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from .config import HORIZON_MAX, DATA_WORK, OUTPUT, FIGURES, TABLES
from .data_loader import load_processed_data, save_processed_data
import importlib
ts_lp = importlib.import_module('src.03_time_series_lp')
panel_lp = importlib.import_module('src.04_panel_lp')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def aggregate_local_to_global(df_panel, var_cols, weight_var='rgdpna'):
    """
    Aggregate country-level variables to global using GDP weights.
    
    Per Extension Section 5:
    C_t^{global} = Σ_i w_{i,t} C_{i,t}, where w_{i,t} = GDP_{i,t} / Σ_j GDP_{j,t}
    
    Parameters
    ----------
    df_panel : DataFrame
        Country-level panel data
    var_cols : list
        Variables to aggregate
    weight_var : str
        Weight variable (GDP)
    
    Returns
    -------
    df_global : DataFrame
        Global aggregated time series
    """
    print("="*80)
    print("AGGREGATING LOCAL TO GLOBAL")
    print("="*80)
    
    df = df_panel.copy()
    
    # Check weight variable
    if weight_var not in df.columns:
        print(f"  ⚠ Weight variable '{weight_var}' not found, using equal weights")
        df[weight_var] = 1.0
    
    # Compute GDP weights by year
    df['year_total_gdp'] = df.groupby('year')[weight_var].transform('sum')
    df['gdp_weight'] = df[weight_var] / df['year_total_gdp']
    
    # Aggregate each variable
    df_global = pd.DataFrame()
    df_global['year'] = sorted(df['year'].unique())
    
    for var in var_cols:
        if var not in df.columns:
            print(f"  ⚠ Variable '{var}' not found, skipping")
            continue
        
        # Weighted average by year
        df['weighted_var'] = df[var] * df['gdp_weight']
        global_var = df.groupby('year')['weighted_var'].sum().reset_index()
        global_var.columns = ['year', f'global_{var}']
        
        df_global = df_global.merge(global_var, on='year', how='left')
        print(f"  Aggregated: {var} → global_{var}")
    
    print(f"\n  Global time series: {len(df_global)} years")
    return df_global


def estimate_aggregated_local_model(df_global, climate_vars, event_vars=None,
                                   outcome_var='global_lnrgdppc'):
    """
    Estimate global regression using aggregated local climate variables.
    
    Per Extension Section 5:
    ΔY_t = θ_1 C_t^{global} + θ_2 E_t^{global} + ε_t
    
    Parameters
    ----------
    df_global : DataFrame
        Global aggregated data
    climate_vars : list
        Global climate variables
    event_vars : list, optional
        Global event variables
    outcome_var : str
        Global outcome variable
    
    Returns
    -------
    irf_results : dict
        IRFs for each aggregated variable
    """
    print("="*80)
    print("ESTIMATING AGGREGATED LOCAL MODEL")
    print("="*80)
    
    df = df_global.copy().sort_values('year').set_index('year')
    
    results = {}
    
    # Estimate IRF for each climate variable
    for var in climate_vars:
        if f'global_{var}' not in df.columns and var not in df.columns:
            print(f"  ⚠ Variable '{var}' not found, skipping")
            continue
        
        var_col = f'global_{var}' if f'global_{var}' in df.columns else var
        
        print(f"\n  Estimating IRF for: {var_col}")
        
        # Build controls (2 lags of outcome and shock)
        controls = ts_lp.build_controls_baseline(df, var_col)
        
        # Estimate IRF
        irf = ts_lp.estimate_full_irf(df, outcome_var, var_col, controls)
        results[var] = irf
    
    # Estimate joint model with all variables
    if len(climate_vars) > 1:
        print(f"\n  Estimating joint model with all climate variables...")
        # This would require a modified version of estimate_full_irf
        # For now, we'll note this as a future extension
    
    return results


def compare_global_vs_local(global_irf, local_irfs, save_path=None):
    """
    Compare global temperature IRF (B&K) with aggregated local IRFs.
    
    Parameters
    ----------
    global_irf : DataFrame
        IRF from global temperature shock (B&K baseline)
    local_irfs : dict
        IRFs from aggregated local climate variables
    save_path : Path, optional
        Path to save comparison plot
    """
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Plot global temperature IRF
    if global_irf is not None and len(global_irf[global_irf['valid']]) > 0:
        global_valid = global_irf[global_irf['valid']].copy()
        ax.plot(global_valid['horizon'], global_valid['coef'],
               'o-', color='darkblue', linewidth=3, markersize=8,
               label='Global Temperature (B&K baseline)', zorder=5)
        ax.fill_between(global_valid['horizon'], 
                       global_valid['ci90_lower'], global_valid['ci90_upper'],
                       alpha=0.2, color='darkblue')
    
    # Plot aggregated local IRFs
    colors = plt.cm.tab10(np.linspace(0, 1, len(local_irfs)))
    for i, (var_name, irf) in enumerate(local_irfs.items()):
        valid_irf = irf[irf['valid']].copy()
        if len(valid_irf) > 0:
            var_label = var_name.replace('_anom', '').replace('_', ' ').title()
            ax.plot(valid_irf['horizon'], valid_irf['coef'],
                   's-', color=colors[i], linewidth=2, markersize=6,
                   label=f'Aggregated Local: {var_label}', alpha=0.8)
    
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('Horizon (years)', fontsize=12)
    ax.set_ylabel('Response of World GDP per capita\n(Cumulative % change)', fontsize=12)
    ax.set_title('Comparison: Global vs Aggregated Local Climate IRFs\n(Extension Figure 4)', 
                fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10, ncol=1)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Saved comparison plot to: {save_path}")
    
    plt.close()


def compute_model_fit_comparison(df_global, global_shock_var, local_vars):
    """
    Compare R² and adjusted R² between global and aggregated local models.
    
    Per Extension Section 6: Test relative explanatory power.
    """
    print("="*80)
    print("MODEL FIT COMPARISON")
    print("="*80)
    
    df = df_global.copy().sort_values('year').set_index('year')
    
    outcome_var = 'global_lnrgdppc'
    
    # 1. Global temperature model (B&K baseline)
    print("\n  Estimating global temperature model...")
    controls_global = ts_lp.build_controls_baseline(df, global_shock_var)
    
    from sklearn.metrics import r2_score
    from scipy.stats import linregress
    
    # Simple R² comparison at h=5
    h = 5
    df['y_future'] = df[outcome_var].shift(-h)
    df['y_base'] = df[outcome_var].shift(1)
    df['y_diff'] = df['y_future'] - df['y_base']
    
    results = {}
    
    # Global model
    if global_shock_var in df.columns:
        df_reg = df[['y_diff', global_shock_var]].dropna()
        if len(df_reg) > 10:
            from sklearn.linear_model import LinearRegression
            X = df_reg[[global_shock_var]]
            y = df_reg['y_diff']
            model = LinearRegression().fit(X, y)
            r2_global = model.score(X, y)
            n_global = len(df_reg)
            results['global_temperature'] = {
                'r2': r2_global,
                'n_obs': n_global
            }
            print(f"    Global model R²: {r2_global:.4f} (n={n_global})")
    
    # Aggregated local models
    for var in local_vars:
        var_col = f'global_{var}' if f'global_{var}' in df.columns else var
        if var_col not in df.columns:
            continue
        
        df_reg = df[['y_diff', var_col]].dropna()
        if len(df_reg) > 10:
            X = df_reg[[var_col]]
            y = df_reg['y_diff']
            model = LinearRegression().fit(X, y)
            r2_local = model.score(X, y)
            n_local = len(df_reg)
            results[f'local_{var}'] = {
                'r2': r2_local,
                'n_obs': n_local
            }
            print(f"    Local {var} R²: {r2_local:.4f} (n={n_local})")
    
    # Save comparison table
    if results:
        df_comparison = pd.DataFrame(results).T
        df_comparison = df_comparison.sort_values('r2', ascending=False)
        
        save_processed_data(df_comparison, 'model_fit_comparison.parquet',
                          "R² comparison: Global vs Aggregated Local models")
        
        print(f"\n  Comparison table:")
        print(df_comparison.to_string())
    
    return results


def run_global_vs_local_comparison():
    """
    Run complete global vs local comparison analysis.
    """
    print("="*80)
    print("GLOBAL VS LOCAL COMPARISON")
    print("Extension of Bilal & Känzig (2024)")
    print("="*80)
    
    # Load panel data
    panel_file = DATA_WORK / "local_climate_panel.parquet"
    if not panel_file.exists():
        print(f"\n⚠ Local climate panel not found: {panel_file}")
        return None
    
    df_panel = pd.read_parquet(panel_file)
    
    # Merge with PWT for GDP weights
    pwt_file = DATA_WORK / "panel_pwt_climate_full.parquet"
    if pwt_file.exists():
        df_pwt = pd.read_parquet(pwt_file)
        df_panel = df_panel.merge(
            df_pwt[['countrycode', 'year', 'lnrgdppc', 'rgdpna', 'pop']],
            on=['countrycode', 'year'],
            how='inner'
        )
    
    # Aggregate local to global
    print("\n" + "="*80)
    climate_vars = ['temp_anom', 'precip_anom', 'pet_anom']
    available_vars = [v for v in climate_vars if v in df_panel.columns]
    
    # Also aggregate outcome
    df_panel['lnrgdppc'] = np.log(df_panel['rgdpna'] / df_panel['pop'])
    
    df_global = aggregate_local_to_global(
        df_panel,
        var_cols=available_vars + ['lnrgdppc'],
        weight_var='rgdpna'
    )
    
    # Load B&K global temperature IRF (or estimate it)
    print("\n" + "="*80)
    print("LOADING B&K GLOBAL TEMPERATURE IRF")
    print("="*80)
    
    global_irf_file = DATA_WORK / "irf_ts_baseline.parquet"
    if global_irf_file.exists():
        global_irf = pd.read_parquet(global_irf_file)
        print(f"  Loaded global IRF from: {global_irf_file}")
    else:
        print("  ⚠ Global IRF not found, will need to estimate from time-series")
        # Would estimate here, but skip for now
        global_irf = None
    
    # Estimate aggregated local IRFs
    print("\n" + "="*80)
    local_irfs = estimate_aggregated_local_model(
        df_global,
        climate_vars=available_vars,
        outcome_var='global_lnrgdppc'
    )
    
    # Compare IRFs
    if global_irf is not None and local_irfs:
        print("\n" + "="*80)
        print("COMPARING IRFs")
        print("="*80)
        
        fig_path = FIGURES / "global_vs_local_comparison.png"
        compare_global_vs_local(global_irf, local_irfs, save_path=fig_path)
    
    # Model fit comparison
    print("\n" + "="*80)
    global_shock_var = 'gtmp_area_weighted_dtfe2s'  # From time-series data
    fit_comparison = compute_model_fit_comparison(
        df_global, global_shock_var, available_vars
    )
    
    print("\n" + "="*80)
    print("GLOBAL VS LOCAL COMPARISON COMPLETE")
    print("="*80)
    
    return {
        'global_irf': global_irf,
        'local_irfs': local_irfs,
        'fit_comparison': fit_comparison
    }


def main():
    """Main function."""
    results = run_global_vs_local_comparison()
    return results


if __name__ == "__main__":
    results = main()

