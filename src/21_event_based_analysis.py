"""
Event-Based Analysis
Extension of Bilal & Känzig (2024)

Estimates IRFs for GDP response to disaster events (floods, storms, droughts, etc.).
Per Extension Section 3.1: γ_h' E_{i,t}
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


def estimate_event_irf(df_panel, event_var, outcome_var='lnrgdppc',
                       country_id='countrycode', time_id='year'):
    """
    Estimate IRF for GDP response to a specific event type.
    
    Model: y_{i,t+h} − y_{i,t−1} = α_i + θ_h * Event_{i,t} + X'β + ε_{i,t+h}
    
    Parameters
    ----------
    df_panel : DataFrame
        Panel data with event counts
    event_var : str
        Event variable name (e.g., 'flood', 'storm', 'drought')
    outcome_var : str
        Outcome variable
    country_id : str
        Country identifier
    time_id : str
        Time identifier
    
    Returns
    -------
    irf_df : DataFrame
        IRF results for event response
    """
    print(f"\nEstimating IRF: {outcome_var} ~ {event_var}")
    print(f"Horizons: 0 to {HORIZON_MAX}")
    
    df = df_panel.copy().sort_values([country_id, time_id])
    
    # Check event variable exists
    if event_var not in df.columns:
        print(f"  ⚠ Event variable '{event_var}' not found")
        return None
    
    # Create outcome differences
    df['y_base'] = df.groupby(country_id)[outcome_var].shift(1)
    
    results = []
    
    for h in range(0, HORIZON_MAX + 1):
        df['y_future'] = df.groupby(country_id)[outcome_var].shift(-h)
        df['y_diff'] = df['y_future'] - df['y_base']
        
        # Prepare regression data
        df_clean = df[[country_id, time_id, 'y_diff', event_var]].dropna()
        
        if len(df_clean) < 50:
            results.append({
                'horizon': h, 'coef': np.nan, 'se': np.nan, 'valid': False
            })
            continue
        
        # Set multi-index
        df_clean = df_clean.set_index([country_id, time_id])
        
        # Simple regression: y_diff ~ event (with country FE)
        y = df_clean['y_diff']
        X = df_clean[[event_var]]
        
        try:
            from linearmodels import PanelOLS
            model = PanelOLS(y, X, entity_effects=True).fit(
                cov_type='kernel', kernel='bartlett', bandwidth=4
            )
            
            coef = model.params.iloc[0]
            se = model.std_errors.iloc[0]
            
            from scipy.stats import norm
            z_90 = norm.ppf(0.95)
            
            results.append({
                'horizon': h,
                'coef': coef,
                'se': se,
                'ci90_lower': coef - z_90 * se,
                'ci90_upper': coef + z_90 * se,
                'n_obs': len(df_clean),
                'n_countries': df_clean.index.get_level_values(0).nunique(),
                'valid': True
            })
            
            if h % 2 == 0:
                print(f"  h={h:2d}: θ = {coef:7.4f} (SE = {se:.4f})")
                
        except Exception as e:
            results.append({
                'horizon': h, 'coef': np.nan, 'se': np.nan, 'valid': False
            })
    
    irf_df = pd.DataFrame(results)
    return irf_df


def estimate_all_event_irfs(df_panel, event_vars=None, outcome_var='lnrgdppc'):
    """
    Estimate IRFs for all event types.
    
    Parameters
    ----------
    df_panel : DataFrame
        Panel data with event variables
    event_vars : list, optional
        List of event variable names (if None, auto-detect)
    outcome_var : str
        Outcome variable
    
    Returns
    -------
    results : dict
        IRFs for each event type
    """
    if event_vars is None:
        # Auto-detect event variables
        event_keywords = ['flood', 'storm', 'drought', 'earthquake', 'volcanic',
                         'wildfire', 'epidemic', 'extreme_temp', 'extreme_heat',
                         'extreme_cold', 'extreme_wet']
        event_vars = [c for c in df_panel.columns 
                     if any(kw in c.lower() for kw in event_keywords) and 
                     c not in ['countrycode', 'year']]
    
    print("="*80)
    print("EVENT-BASED IRF ANALYSIS")
    print("="*80)
    print(f"\nEvent variables to analyze: {event_vars}")
    
    results = {}
    
    for event_var in event_vars:
        # Check if variable has variation
        event_counts = df_panel[event_var].sum() if event_var in df_panel.columns else 0
        if event_counts < 10:
            print(f"\n  ⚠ {event_var}: insufficient events ({event_counts:.0f}), skipping")
            continue
        
        print(f"\n{'='*80}")
        print(f"Analyzing: {event_var}")
        print(f"  Total events: {event_counts:.0f}")
        irf = estimate_event_irf(df_panel, event_var, outcome_var)
        
        if irf is not None:
            results[event_var] = irf
    
    return results


def plot_event_irfs(results, save_path=None, max_events=6):
    """
    Plot IRFs for multiple event types.
    """
    # Select top events by frequency
    event_list = list(results.keys())[:max_events]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(event_list)))
    
    for i, (event_var, irf) in enumerate(zip(event_list, [results[e] for e in event_list])):
        ax = axes[i]
        
        valid_irf = irf[irf['valid']].copy()
        if len(valid_irf) > 0:
            horizons = valid_irf['horizon'].values
            coefs = valid_irf['coef'].values
            ci_lower = valid_irf['ci90_lower'].values
            ci_upper = valid_irf['ci90_upper'].values
            
            ax.fill_between(horizons, ci_lower, ci_upper, alpha=0.2, color=colors[i])
            ax.plot(horizons, coefs, 'o-', color=colors[i], linewidth=2, markersize=6)
            ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
            ax.set_xlabel('Horizon (years)', fontsize=10)
            ax.set_ylabel('Response (% change)', fontsize=10)
            ax.set_title(f'{event_var.replace("_", " ").title()}', fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for i in range(len(event_list), len(axes)):
        axes[i].axis('off')
    
    plt.suptitle('IRFs: GDP Response to Disaster Events', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Saved plot to: {save_path}")
    
    plt.close()


def run_event_analysis():
    """
    Run complete event-based analysis.
    """
    print("="*80)
    print("EVENT-BASED ANALYSIS")
    print("Extension of Bilal & Känzig (2024)")
    print("="*80)
    
    # Load local climate panel (with disasters)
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
    
    # Merge with PWT GDP data
    pwt_file = DATA_WORK / "panel_pwt_climate_full.parquet"
    if pwt_file.exists():
        df_pwt = pd.read_parquet(pwt_file)
        # Merge on countrycode and year
        df_panel = df_panel.merge(
            df_pwt[['countrycode', 'year', 'lnrgdppc', 'rgdpna', 'pop']],
            on=['countrycode', 'year'],
            how='inner'
        )
        print(f"\n  Merged with PWT data: {len(df_panel):,} observations")
    
    print(f"\n  Panel ready:")
    print(f"    Countries: {df_panel['countrycode'].nunique()}")
    print(f"    Years: {df_panel['year'].min():.0f} - {df_panel['year'].max():.0f}")
    
    # Estimate IRFs for disaster events
    disaster_events = ['flood', 'storm', 'drought', 'earthquake', 'volcanic', 'wildfire', 
                      'epidemic', 'extreme_temp']
    
    results = estimate_all_event_irfs(df_panel, event_vars=disaster_events)
    
    # Plot results
    if results:
        print(f"\n{'='*80}")
        print("GENERATING EVENT IRF PLOTS")
        print(f"{'='*80}")
        
        fig_path = FIGURES / "event_irfs_disasters.png"
        plot_event_irfs(results, save_path=fig_path, max_events=6)
        
        # Save results
        for event_var, irf in results.items():
            save_processed_data(irf, f"irf_event_{event_var}.parquet",
                              f"IRF for {event_var} events")
    
    print("\n" + "="*80)
    print("EVENT-BASED ANALYSIS COMPLETE")
    print("="*80)
    
    return results


def main():
    """Main function."""
    results = run_event_analysis()
    return results


if __name__ == "__main__":
    results = main()

