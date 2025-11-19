"""
Local vs Global & External Shocks
Bilal & Känzig (2024) - Section 7

1. Global vs Local shocks jointly estimated
2. External (spillover) shocks
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from .config import HORIZON_MAX, DATA_WORK, OUTPUT, FIGURES, TABLES
from .data_loader import load_processed_data, save_processed_data
import importlib
panel_lp = importlib.import_module('src.04_panel_lp')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def estimate_joint_global_local_irf(df_panel, global_shock_var, local_shock_var,
                                    country_id='countrycode', outcome_var='lnrgdppc'):
    """
    Estimate panel LPs with both global and local shocks jointly.
    
    Model: y_{i,t+h} − y_{i,t−1} = α_i + θ_global * T_global_t + θ_local * T_local_{i,t} + ...
    
    Parameters
    ----------
    df_panel : DataFrame
        Panel data
    global_shock_var : str
        Global shock variable
    local_shock_var : str
        Local (country) shock variable  
    country_id : str
        Country identifier
    outcome_var : str
        Outcome variable
    
    Returns
    -------
    results : dict
        IRFs for both shocks
    """
    print(f"\nEstimating joint global and local shock IRFs...")
    print(f"  Global shock: {global_shock_var}")
    print(f"  Local shock: {local_shock_var}")
    
    df = df_panel.copy().sort_values([country_id, 'year'])
    
    # Check variables exist
    required = [country_id, 'year', outcome_var, global_shock_var, local_shock_var]
    missing = [v for v in required if v not in df.columns]
    if missing:
        raise ValueError(f"Missing variables: {missing}")
    
    # Create outcome differences
    df['y_base'] = df.groupby(country_id)[outcome_var].shift(1)
    
    results_global = []
    results_local = []
    
    for h in range(0, HORIZON_MAX + 1):
        df['y_future'] = df.groupby(country_id)[outcome_var].shift(-h)
        df['y_diff'] = df['y_future'] - df['y_base']
        
        # Prepare data
        df_clean = df[[country_id, 'year', 'y_diff', global_shock_var, local_shock_var]].dropna()
        
        if len(df_clean) < 50:
            results_global.append({
                'horizon': h, 'coef': np.nan, 'se': np.nan, 'valid': False
            })
            results_local.append({
                'horizon': h, 'coef': np.nan, 'se': np.nan, 'valid': False
            })
            continue
        
        # Set multi-index
        df_clean = df_clean.set_index([country_id, 'year'])
        
        # Prepare regression
        y = df_clean['y_diff']
        X = df_clean[[global_shock_var, local_shock_var]]
        
        try:
            from linearmodels import PanelOLS
            model = PanelOLS(y, X, entity_effects=True).fit(
                cov_type='kernel', kernel='bartlett', bandwidth=4
            )
            
            # Global shock coefficient
            coef_global = model.params.iloc[0]
            se_global = model.std_errors.iloc[0]
            
            # Local shock coefficient
            coef_local = model.params.iloc[1]
            se_local = model.std_errors.iloc[1]
            
            from scipy.stats import norm
            z_90 = norm.ppf(0.95)
            
            results_global.append({
                'horizon': h,
                'coef': coef_global,
                'se': se_global,
                'ci90_lower': coef_global - z_90 * se_global,
                'ci90_upper': coef_global + z_90 * se_global,
                'valid': True
            })
            
            results_local.append({
                'horizon': h,
                'coef': coef_local,
                'se': se_local,
                'ci90_lower': coef_local - z_90 * se_local,
                'ci90_upper': coef_local + z_90 * se_local,
                'valid': True
            })
            
            if h % 2 == 0:  # Print every 2 horizons
                print(f"  h={h:2d}: θ_global = {coef_global:7.4f}, θ_local = {coef_local:7.4f}")
                
        except Exception as e:
            print(f"  Error at h={h}: {e}")
            results_global.append({'horizon': h, 'coef': np.nan, 'valid': False})
            results_local.append({'horizon': h, 'coef': np.nan, 'valid': False})
    
    irf_global = pd.DataFrame(results_global)
    irf_local = pd.DataFrame(results_local)
    
    return {
        'global': irf_global,
        'local': irf_local
    }


def plot_global_vs_local(irf_global, irf_local, save_path=None):
    """
    Plot global vs local shock IRFs.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Global shock
    ax1 = axes[0]
    global_valid = irf_global[irf_global['valid']].copy()
    if len(global_valid) > 0:
        horizons = global_valid['horizon'].values
        coefs = global_valid['coef'].values
        ci_lower = global_valid['ci90_lower'].values
        ci_upper = global_valid['ci90_upper'].values
        
        ax1.fill_between(horizons, ci_lower, ci_upper, alpha=0.2, color='blue')
        ax1.plot(horizons, coefs, 'o-', color='darkblue', linewidth=2, markersize=6)
        ax1.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax1.set_xlabel('Horizon (years)', fontsize=12)
        ax1.set_ylabel('Response (% change)', fontsize=12)
        ax1.set_title('Global Temperature Shock', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
    
    # Plot 2: Local shock
    ax2 = axes[1]
    local_valid = irf_local[irf_local['valid']].copy()
    if len(local_valid) > 0:
        horizons = local_valid['horizon'].values
        coefs = local_valid['coef'].values
        ci_lower = local_valid['ci90_lower'].values
        ci_upper = local_valid['ci90_upper'].values
        
        ax2.fill_between(horizons, ci_lower, ci_upper, alpha=0.2, color='red')
        ax2.plot(horizons, coefs, 'o-', color='darkred', linewidth=2, markersize=6)
        ax2.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax2.set_xlabel('Horizon (years)', fontsize=12)
        ax2.set_ylabel('Response (% change)', fontsize=12)
        ax2.set_title('Local Temperature Shock', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
    
    plt.suptitle('Joint Estimation: Global vs Local Shocks', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to: {save_path}")
    
    plt.close()


def run_global_local_analysis():
    """
    Run global vs local shock analysis.
    """
    print("="*80)
    print("GLOBAL VS LOCAL SHOCKS")
    print("Bilal & Känzig (2024) - Section 7")
    print("="*80)
    
    # Load panel data
    panel_file = DATA_WORK / "panel_pwt_climate_full.parquet"
    if not panel_file.exists():
        raise FileNotFoundError(f"Panel data not found: {panel_file}")
    
    df = pd.read_parquet(panel_file)
    
    # Identify shock variables
    global_shock = 'global_gtmp_area_weighted_dtfe2s'
    local_shock = 'tmp_shock_dtfe2s'  # Country-level shock
    
    # Check if local shocks exist
    if local_shock not in df.columns:
        print(f"  ⚠ Local shock variable {local_shock} not found")
        print("  Checking for alternatives...")
        local_shock_vars = [c for c in df.columns if 'shock' in c.lower() and 'global' not in c.lower()]
        if local_shock_vars:
            local_shock = local_shock_vars[0]
            print(f"  Using: {local_shock}")
        else:
            print("  ⚠ No local shocks found - skipping joint estimation")
            return None
    
    if global_shock not in df.columns:
        global_shock_vars = [c for c in df.columns if 'global' in c.lower() and 'dtfe' in c]
        if global_shock_vars:
            global_shock = global_shock_vars[0]
    
    print(f"\n  Global shock: {global_shock}")
    print(f"  Local shock: {local_shock}")
    
    # Estimate joint IRFs
    results = estimate_joint_global_local_irf(
        df, global_shock, local_shock
    )
    
    # Plot comparison
    print(f"\nGenerating comparison plot...")
    fig_path = FIGURES / "global_vs_local_shocks.png"
    plot_global_vs_local(results['global'], results['local'], save_path=fig_path)
    
    # Save results
    save_processed_data(results['global'], 'irf_global_joint.parquet',
                      "Global shock IRF (joint estimation)")
    save_processed_data(results['local'], 'irf_local_joint.parquet',
                      "Local shock IRF (joint estimation)")
    
    # Summary table
    comparison = pd.DataFrame({
        'horizon': results['global']['horizon'],
        'global_coef': results['global']['coef'],
        'local_coef': results['local']['coef'],
        'difference': results['global']['coef'] - results['local']['coef']
    })
    
    table_path = TABLES / "global_vs_local_comparison.csv"
    comparison.to_csv(table_path, index=False)
    print(f"Saved comparison table to: {table_path}")
    
    return results


def main():
    """Main function."""
    results = run_global_local_analysis()
    return results


if __name__ == "__main__":
    results = main()

