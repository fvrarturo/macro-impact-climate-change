"""
Panel Local Projections
Bilal & Känzig (2024) - Section 5

Estimates panel LPs with country fixed effects and Driscoll-Kraay standard errors.

Model: y_{i,t+h} − y_{i,t−1} = α_{i,h} + θ_h * T_shock_t + x'_t β_h + x'_{i,t} γ_h + ε_{i,t+h}

Horizons: h = 0, ..., 10
Inference: Driscoll-Kraay standard errors
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from linearmodels import PanelOLS

from .config import (
    HORIZON_MAX, SHOCK_LAGS, GDP_LAGS, CI_68, CI_90,
    DATA_WORK, OUTPUT, FIGURES, TABLES, MAIN_SAMPLE_START, MAIN_SAMPLE_END
)
from .data_loader import load_processed_data, save_processed_data

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def prepare_panel_data(df_panel, shock_var, country_id='countrycode', time_id='year'):
    """
    Prepare panel dataset for local projections.
    
    Parameters
    ----------
    df_panel : DataFrame
        Panel data
    shock_var : str
        Shock variable name (should be global, same for all countries)
    country_id : str
        Country identifier column
    time_id : str
        Time identifier column
    
    Returns
    -------
    df_clean : DataFrame
        Cleaned panel data ready for regression
    """
    df = df_panel.copy()
    
    # Ensure we have required columns
    required = [country_id, time_id, shock_var]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    # Create outcome variable if needed
    if 'lnrgdppc' not in df.columns:
        if 'rgdpna' in df.columns and 'pop' in df.columns:
            df['rgdppc'] = df['rgdpna'] / df['pop']
            df['lnrgdppc'] = np.log(df['rgdppc'])
        else:
            raise ValueError("Cannot create lnrgdppc - missing rgdpna or pop")
    
    # Sort by country and time
    df = df.sort_values([country_id, time_id]).reset_index(drop=True)
    
    # Remove rows with missing outcome or shock
    df_clean = df[[country_id, time_id, 'lnrgdppc', shock_var]].dropna()
    
    print(f"Panel data prepared:")
    print(f"  Countries: {df_clean[country_id].nunique()}")
    print(f"  Years: {df_clean[time_id].min():.0f} - {df_clean[time_id].max():.0f}")
    print(f"  Observations: {len(df_clean):,}")
    
    return df_clean


def build_panel_controls(df_panel, shock_var, country_id='countrycode', 
                        include_global=False):
    """
    Build control variables for panel regression.
    
    Parameters
    ----------
    df_panel : DataFrame
        Panel data
    shock_var : str
        Shock variable name
    country_id : str
        Country identifier
    include_global : bool
        Whether to include global controls (oil, treasury)
    
    Returns
    -------
    controls_df : DataFrame
        Control variables (with same index as df_panel)
    """
    df = df_panel.copy().sort_values([country_id, 'year'])
    controls_df = pd.DataFrame(index=df.index)
    
    # Country-specific GDP growth lags
    outcome_var = 'lnrgdppc'
    if outcome_var in df.columns:
        # Compute growth by country
        df['gdp_growth'] = df.groupby(country_id)[outcome_var].diff()
        
        # Create lags by country
        for lag in range(1, GDP_LAGS + 1):
            # Shift growth by lag
            df[f'gdp_growth_lag{lag}'] = df.groupby(country_id)['gdp_growth'].shift(lag)
            controls_df[f'gdp_growth_lag{lag}'] = df[f'gdp_growth_lag{lag}'].values
    
    # Shock lags (global, so same for all countries in a year)
    if shock_var in df.columns:
        # Group by year to get global shock lags
        for lag in range(1, SHOCK_LAGS + 1):
            # For global shocks, same lag for all countries
            shock_lag = df.groupby('year')[shock_var].first().shift(lag)
            controls_df[f'shock_lag{lag}'] = df['year'].map(shock_lag)
    
    # Global controls (if available and requested)
    if include_global:
        if 'dlnpoil_wti' in df.columns:
            for lag in range(1, 3):
                oil_lag = df.groupby('year')['dlnpoil_wti'].first().shift(lag)
                controls_df[f'oil_lag{lag}'] = df['year'].map(oil_lag)
        
        if 'treasury1y' in df.columns:
            for lag in range(1, 3):
                treasury_lag = df.groupby('year')['treasury1y'].first().shift(lag)
                controls_df[f'treasury_lag{lag}'] = df['year'].map(treasury_lag)
    
    return controls_df


def estimate_panel_lp_horizon(df_panel, outcome_var, shock_var, horizon,
                               controls_df, country_id='countrycode', 
                               time_id='year', use_dk=True):
    """
    Estimate panel local projection for a single horizon.
    
    Model: y_{i,t+h} − y_{i,t−1} = α_i + θ*shock_t + X'β + ε_{i,t+h}
    
    Parameters
    ----------
    df_panel : DataFrame
        Panel data
    outcome_var : str
        Outcome variable
    shock_var : str
        Shock variable
    horizon : int
        Forecast horizon
    controls_df : DataFrame
        Control variables
    country_id : str
        Country identifier
    time_id : str
        Time identifier
    use_dk : bool
        Whether to use Driscoll-Kraay standard errors
    
    Returns
    -------
    result : dict
        Estimation results
    """
    # Create dependent variable
    df_work = df_panel.copy()
    df_work = df_work.sort_values([country_id, time_id]).reset_index(drop=True)
    
    # y_{t-1} and y_{t+h}
    df_work['y_base'] = df_work.groupby(country_id)[outcome_var].shift(1)
    df_work['y_future'] = df_work.groupby(country_id)[outcome_var].shift(-horizon)
    df_work['y_diff'] = df_work['y_future'] - df_work['y_base']
    
    # Prepare regressors
    X_vars = [shock_var]
    
    # Add controls
    for col in controls_df.columns:
        if col not in df_work.columns:
            df_work[col] = controls_df[col].values
        if col in df_work.columns:
            X_vars.append(col)
    
    # Remove rows with missing data
    vars_needed = ['y_diff', country_id, time_id] + X_vars
    df_clean = df_work[vars_needed].dropna().copy()
    
    if len(df_clean) < 50:
        return {
            'horizon': horizon,
            'coef': np.nan,
            'se': np.nan,
            'ci68_lower': np.nan,
            'ci68_upper': np.nan,
            'ci90_lower': np.nan,
            'ci90_upper': np.nan,
            'n_obs': len(df_clean),
            'n_countries': 0,
            'valid': False
        }
    
    # Set multi-index for panel
    df_clean = df_clean.set_index([country_id, time_id])
    
    # Prepare regression
    y = df_clean['y_diff']
    X = df_clean[X_vars]
    
    try:
        # Panel OLS with fixed effects (entity = country)
        if use_dk:
            # Driscoll-Kraay standard errors
            # Note: linearmodels doesn't have direct DK, so we use kernel with time clusters
            model = PanelOLS(y, X, entity_effects=True).fit(
                cov_type='kernel', kernel='bartlett', bandwidth=4
            )
        else:
            # Regular panel with cluster-robust SEs
            model = PanelOLS(y, X, entity_effects=True).fit(
                cov_type='clustered', cluster_entity=True
            )
        
        # Extract shock coefficient (first variable)
        coef = model.params.iloc[0]
        se = model.std_errors.iloc[0]
        
        # Confidence intervals
        from scipy.stats import norm
        z_68 = norm.ppf(1 - CI_68/2)
        z_90 = norm.ppf(1 - CI_90/2)
        
        ci68_lower = coef - z_68 * se
        ci68_upper = coef + z_68 * se
        ci90_lower = coef - z_90 * se
        ci90_upper = coef + z_90 * se
        
        n_countries = df_clean.index.get_level_values(0).nunique()
        
        result = {
            'horizon': horizon,
            'coef': coef,
            'se': se,
            'ci68_lower': ci68_lower,
            'ci68_upper': ci68_upper,
            'ci90_lower': ci90_lower,
            'ci90_upper': ci90_upper,
            'n_obs': len(df_clean),
            'n_countries': n_countries,
            'valid': True
        }
        
        return result
        
    except Exception as e:
        print(f"Error estimating panel LP at horizon {horizon}: {e}")
        import traceback
        traceback.print_exc()
        return {
            'horizon': horizon,
            'coef': np.nan,
            'se': np.nan,
            'ci68_lower': np.nan,
            'ci68_upper': np.nan,
            'ci90_lower': np.nan,
            'ci90_upper': np.nan,
            'n_obs': 0,
            'n_countries': 0,
            'valid': False
        }


def estimate_panel_full_irf(df_panel, outcome_var, shock_var, controls_df,
                            country_id='countrycode', time_id='year',
                            use_dk=True):
    """
    Estimate full panel IRF for all horizons.
    
    Parameters
    ----------
    df_panel : DataFrame
        Panel data
    outcome_var : str
        Outcome variable
    shock_var : str
        Shock variable
    controls_df : DataFrame
        Control variables
    country_id : str
        Country identifier
    time_id : str
        Time identifier
    use_dk : bool
        Whether to use Driscoll-Kraay SEs
    
    Returns
    -------
    irf_df : DataFrame
        IRF results
    """
    print(f"\nEstimating Panel IRF: {outcome_var} ~ {shock_var}")
    print(f"Horizons: 0 to {HORIZON_MAX}")
    print(f"Inference: {'Driscoll-Kraay' if use_dk else 'Clustered'}")
    
    results = []
    
    for h in range(0, HORIZON_MAX + 1):
        result = estimate_panel_lp_horizon(
            df_panel, outcome_var, shock_var, h, controls_df,
            country_id=country_id, time_id=time_id, use_dk=use_dk
        )
        results.append(result)
        
        if result['valid']:
            print(f"  h={h:2d}: θ = {result['coef']:7.4f} (SE = {result['se']:.4f}, "
                  f"N = {result['n_obs']:,}, Countries = {result['n_countries']})")
    
    irf_df = pd.DataFrame(results)
    
    return irf_df


def plot_panel_irf(irf_df, shock_name="Global Temperature Shock",
                   outcome_name="GDP per capita",
                   save_path=None, show=True):
    """
    Plot panel IRF with confidence bands.
    """
    valid_irf = irf_df[irf_df['valid']].copy()
    
    if len(valid_irf) == 0:
        print("No valid IRF points to plot")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    horizons = valid_irf['horizon'].values
    coefs = valid_irf['coef'].values
    ci90_lower = valid_irf['ci90_lower'].values
    ci90_upper = valid_irf['ci90_upper'].values
    ci68_lower = valid_irf['ci68_lower'].values
    ci68_upper = valid_irf['ci68_upper'].values
    
    # Plot confidence bands
    ax.fill_between(horizons, ci90_lower, ci90_upper, 
                    alpha=0.2, color='red', label='90% CI')
    ax.fill_between(horizons, ci68_lower, ci68_upper, 
                    alpha=0.3, color='red', label='68% CI')
    
    # Plot point estimates
    ax.plot(horizons, coefs, 'o-', color='darkred', linewidth=2, 
            markersize=8, label='Point estimate')
    
    # Zero line
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    ax.set_xlabel('Horizon (years)', fontsize=12)
    ax.set_ylabel(f'Response of {outcome_name}\n(Cumulative % change)', fontsize=12)
    ax.set_title(f'Panel IRF: {outcome_name} to {shock_name}', fontsize=14, fontweight='bold')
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


def run_panel_analysis(shock_var='global_gtmp_area_weighted_dtfe2s',
                      control_spec='baseline', sample_window=None):
    """
    Run complete panel local projection analysis.
    
    Parameters
    ----------
    shock_var : str
        Global shock variable
    control_spec : str
        Control specification ('baseline', 'expanded')
    sample_window : tuple, optional
        (start_year, end_year) to filter sample
    
    Returns
    -------
    results : dict
        Analysis results
    """
    print("="*80)
    print("PANEL LOCAL PROJECTIONS")
    print("Bilal & Känzig (2024) - Section 5")
    print("="*80)
    
    # Load panel data
    panel_file = DATA_WORK / "panel_pwt_climate_full.parquet"
    if not panel_file.exists():
        raise FileNotFoundError(f"Panel data not found: {panel_file}")
    
    print(f"\nLoading data from: {panel_file}")
    df = pd.read_parquet(panel_file)
    
    # Filter sample window if specified
    if sample_window:
        start_year, end_year = sample_window
        df = df[(df['year'] >= start_year) & (df['year'] <= end_year)].copy()
        print(f"  Filtered to sample: {start_year}-{end_year}")
    
    print(f"  Countries: {df['countrycode'].nunique()}")
    print(f"  Years: {df['year'].min():.0f} - {df['year'].max():.0f}")
    print(f"  Observations: {len(df):,}")
    
    # Check shock variable
    if shock_var not in df.columns:
        print(f"  ⚠ Shock variable {shock_var} not found, checking alternatives...")
        shock_vars = [c for c in df.columns if 'global' in c.lower() and ('dtfe' in c or 'shock' in c.lower())]
        if shock_vars:
            shock_var = shock_vars[0]
            print(f"  Using: {shock_var}")
        else:
            raise ValueError("No global shock variable found")
    
    # Prepare panel data
    df_panel = prepare_panel_data(df, shock_var)
    
    # Build controls
    print(f"\nBuilding controls: {control_spec}")
    include_global = (control_spec == 'expanded')
    controls = build_panel_controls(df_panel, shock_var, include_global=include_global)
    print(f"  Control variables: {list(controls.columns)}")
    
    # Estimate IRF
    print(f"\nEstimating Panel IRF...")
    irf = estimate_panel_full_irf(
        df_panel, 'lnrgdppc', shock_var, controls, use_dk=True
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
    fig_name = f"figure5_panel_irf_{control_spec}"
    if sample_window:
        fig_name += f"_{sample_window[0]}_{sample_window[1]}"
    fig_path = FIGURES / f"{fig_name}.png"
    plot_panel_irf(irf, shock_name="Global Temperature Shock",
                  outcome_name="GDP per capita",
                  save_path=fig_path, show=False)
    
    # Save results
    results_name = f"irf_panel_{control_spec}"
    if sample_window:
        results_name += f"_{sample_window[0]}_{sample_window[1]}"
    results_path = DATA_WORK / f"{results_name}.parquet"
    save_processed_data(irf, results_path.name,
                      f"Panel IRF ({control_spec} controls)")
    
    # Summary table
    summary_table = irf[['horizon', 'coef', 'se', 'ci90_lower', 'ci90_upper', 'n_obs', 'n_countries']].copy()
    summary_table['coef_pct'] = summary_table['coef'] * 100
    summary_table['ci90_lower_pct'] = summary_table['ci90_lower'] * 100
    summary_table['ci90_upper_pct'] = summary_table['ci90_upper'] * 100
    
    table_name = f"table_panel_irf_{control_spec}"
    if sample_window:
        table_name += f"_{sample_window[0]}_{sample_window[1]}"
    table_path = TABLES / f"{table_name}.csv"
    summary_table.to_csv(table_path, index=False)
    print(f"Saved summary table to: {table_path}")
    
    return {
        'irf': irf,
        'shock_var': shock_var,
        'control_spec': control_spec,
        'sample_window': sample_window,
        'n_countries': df_panel['countrycode'].nunique(),
        'n_obs': len(df_panel)
    }


def main():
    """Main function to run panel analysis."""
    # Baseline specification
    results_baseline = run_panel_analysis(
        shock_var='global_gtmp_area_weighted_dtfe2s',
        control_spec='baseline'
    )
    
    # Sample windows (post oil shocks)
    results_1985 = run_panel_analysis(
        shock_var='global_gtmp_area_weighted_dtfe2s',
        control_spec='baseline',
        sample_window=(1985, 2019)
    )
    
    # Expanded controls
    results_expanded = run_panel_analysis(
        shock_var='global_gtmp_area_weighted_dtfe2s',
        control_spec='expanded'
    )
    
    print("\n" + "="*80)
    print("PANEL ANALYSIS COMPLETE")
    print("="*80)
    
    return {
        'baseline': results_baseline,
        'post_1985': results_1985,
        'expanded': results_expanded
    }


if __name__ == "__main__":
    results = main()

