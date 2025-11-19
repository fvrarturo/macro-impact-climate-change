"""
Local Climate Local Projections
Extension of Bilal & Känzig (2024)

Multi-variate local projections with multiple climate variables.
Per Extension Section 3.1:

Δy_{i,t+h} = α_{i,h} + β_{1,h} TempAnom_{i,t} + β_{2,h} PrecipAnom_{i,t} +
             β_{3,h} PETAnom_{i,t} + β_{4,h} WindAnom_{i,t} +
             γ_h' E_{i,t} + Z_{i,t}' δ_h + ε_{i,t+h}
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


def estimate_multivariate_climate_lp(df_panel, climate_vars, event_vars=None,
                                    outcome_var='lnrgdppc', country_id='countrycode',
                                    time_id='year'):
    """
    Estimate multi-variate local projection with multiple climate variables.
    
    Parameters
    ----------
    df_panel : DataFrame
        Panel data with climate anomalies and events
    climate_vars : list
        List of climate anomaly variables (e.g., ['temp_anom', 'precip_anom'])
    event_vars : list, optional
        List of event variables
    outcome_var : str
        Outcome variable
    country_id : str
        Country identifier
    time_id : str
        Time identifier
    
    Returns
    -------
    results : dict
        IRFs for each climate variable
    """
    print("="*80)
    print("MULTI-VARIATE LOCAL CLIMATE LPs")
    print("="*80)
    print(f"\nClimate variables: {climate_vars}")
    if event_vars:
        print(f"Event variables: {event_vars}")
    
    df = df_panel.copy().sort_values([country_id, time_id])
    
    # Check variables exist
    missing = [v for v in climate_vars if v not in df.columns]
    if missing:
        print(f"  ⚠ Missing climate variables: {missing}")
        climate_vars = [v for v in climate_vars if v in df.columns]
    
    if event_vars:
        missing_events = [v for v in event_vars if v not in df.columns]
        if missing_events:
            print(f"  ⚠ Missing event variables: {missing_events}")
            event_vars = [v for v in event_vars if v in df.columns]
    
    # Create outcome differences
    df['y_base'] = df.groupby(country_id)[outcome_var].shift(1)
    
    # Estimate IRF for each climate variable
    results = {}
    
    for var in climate_vars:
        print(f"\n{'='*60}")
        print(f"Estimating IRF for: {var}")
        print(f"{'='*60}")
        
        var_results = []
        
        for h in range(0, HORIZON_MAX + 1):
            df['y_future'] = df.groupby(country_id)[outcome_var].shift(-h)
            df['y_diff'] = df['y_future'] - df['y_base']
            
            # Prepare regression: include all climate vars + events + controls
            reg_vars = [var]  # Main variable
            
            # Add other climate vars as controls
            other_climate = [v for v in climate_vars if v != var]
            reg_vars.extend(other_climate)
            
            # Add events if provided
            if event_vars:
                reg_vars.extend(event_vars)
            
            # Prepare data
            df_clean = df[[country_id, time_id, 'y_diff'] + reg_vars].dropna()
            
            if len(df_clean) < 100:
                var_results.append({
                    'horizon': h, 'coef': np.nan, 'se': np.nan, 'valid': False
                })
                continue
            
            # Set multi-index
            df_clean = df_clean.set_index([country_id, time_id])
            
            # Regression
            y = df_clean['y_diff']
            X = df_clean[reg_vars]
            
            try:
                from linearmodels import PanelOLS
                model = PanelOLS(y, X, entity_effects=True).fit(
                    cov_type='kernel', kernel='bartlett', bandwidth=4
                )
                
                # Coefficient for main variable (first in reg_vars)
                coef = model.params.iloc[0]
                se = model.std_errors.iloc[0]
                
                from scipy.stats import norm
                z_90 = norm.ppf(0.95)
                
                var_results.append({
                    'horizon': h,
                    'coef': coef,
                    'se': se,
                    'ci90_lower': coef - z_90 * se,
                    'ci90_upper': coef + z_90 * se,
                    'n_obs': len(df_clean),
                    'valid': True
                })
                
                if h % 2 == 0:
                    print(f"  h={h:2d}: θ = {coef:7.4f} (SE = {se:.4f})")
                    
            except Exception as e:
                var_results.append({
                    'horizon': h, 'coef': np.nan, 'se': np.nan, 'valid': False
                })
        
        results[var] = pd.DataFrame(var_results)
    
    return results


def plot_multivariate_irfs(results, save_path=None):
    """
    Plot IRFs for multiple climate variables.
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
    
    for i, (var_name, irf) in enumerate(results.items()):
        valid_irf = irf[irf['valid']].copy()
        if len(valid_irf) > 0:
            horizons = valid_irf['horizon'].values
            coefs = valid_irf['coef'].values
            
            # Plot with confidence bands
            ax.fill_between(horizons, valid_irf['ci90_lower'], valid_irf['ci90_upper'],
                          alpha=0.15, color=colors[i])
            ax.plot(horizons, coefs, 'o-', color=colors[i], 
                   linewidth=2, markersize=6, label=var_name.replace('_', ' ').title())
    
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('Horizon (years)', fontsize=12)
    ax.set_ylabel('Response of GDP per capita\n(Cumulative % change)', fontsize=12)
    ax.set_title('Multi-Variate Local Climate IRFs\n(Temperature, Precipitation, PET)', 
                fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Saved plot to: {save_path}")
    
    plt.close()


def run_local_climate_analysis():
    """
    Run complete local climate multi-variate analysis.
    """
    print("="*80)
    print("LOCAL CLIMATE MULTI-VARIATE ANALYSIS")
    print("Extension of Bilal & Känzig (2024)")
    print("="*80)
    
    # Load local climate panel
    panel_file = DATA_WORK / "local_climate_panel.parquet"
    if not panel_file.exists():
        print(f"\n⚠ Local climate panel not found: {panel_file}")
        print("  Running feature engineering first...")
        try:
            import importlib
            feature_eng = importlib.import_module('src.20_feature_engineering_climate')
            df_panel = feature_eng.create_local_climate_panel()
        except Exception as e:
            print(f"  ⚠ Feature engineering failed: {e}")
            return None
    else:
        df_panel = pd.read_parquet(panel_file)
    
    # Merge with PWT GDP
    pwt_file = DATA_WORK / "panel_pwt_climate_full.parquet"
    if pwt_file.exists():
        df_pwt = pd.read_parquet(pwt_file)
        df_panel = df_panel.merge(
            df_pwt[['countrycode', 'year', 'lnrgdppc']],
            on=['countrycode', 'year'],
            how='inner'
        )
    
    # Define climate variables
    climate_vars = ['temp_anom', 'precip_anom', 'pet_anom']
    
    # Check what's available
    available_climate = [v for v in climate_vars if v in df_panel.columns]
    print(f"\n  Available climate variables: {available_climate}")
    
    # Event variables (top disasters)
    event_vars = ['flood', 'storm', 'drought']  # Top 3 by frequency
    
    # Estimate multi-variate IRFs
    results = estimate_multivariate_climate_lp(
        df_panel, 
        climate_vars=available_climate,
        event_vars=[e for e in event_vars if e in df_panel.columns]
    )
    
    # Plot results
    if results:
        print(f"\n{'='*80}")
        print("GENERATING MULTI-VARIATE IRF PLOTS")
        print(f"{'='*80}")
        
        fig_path = FIGURES / "local_climate_multivariate_irfs.png"
        plot_multivariate_irfs(results, save_path=fig_path)
        
        # Save results
        for var_name, irf in results.items():
            save_processed_data(irf, f"irf_local_climate_{var_name}.parquet",
                              f"IRF for {var_name}")
    
    print("\n" + "="*80)
    print("LOCAL CLIMATE ANALYSIS COMPLETE")
    print("="*80)
    
    return results


def main():
    """Main function."""
    results = run_local_climate_analysis()
    return results


if __name__ == "__main__":
    results = main()

