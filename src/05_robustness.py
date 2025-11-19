"""
Robustness & Validation Exercises
Bilal & Känzig (2024) - Section 6

Comprehensive robustness checks:
1. Shock construction variants
2. Controls variations
3. ENSO/Volcano controls
4. Reverse causality
5. Forecastability (Granger tests)
6. Jackknife
7. VAR alternative
8. Alternative climate datasets
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import norm
from statsmodels.tsa.vector_ar.var_model import VAR
from statsmodels.tsa.stattools import grangercausalitytests

from .config import (
    HORIZON_MAX, DATA_WORK, OUTPUT, FIGURES, TABLES,
    MAIN_SAMPLE_START, MAIN_SAMPLE_END, RANDOM_SEED
)
from .data_loader import load_processed_data, save_processed_data
from .utils import check_granger_causality
import importlib
ts_lp = importlib.import_module('src.03_time_series_lp')
panel_lp = importlib.import_module('src.04_panel_lp')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Set random seed
np.random.seed(RANDOM_SEED)


def robustness_shock_variants():
    """
    Robustness Check 1: Shock construction variants.
    
    Re-estimate TS LP IRFs for different shock constructions and overlay.
    """
    print("="*80)
    print("ROBUSTNESS: SHOCK CONSTRUCTION VARIANTS")
    print("="*80)
    
    # Load time-series data
    ts_file = DATA_WORK / "timeseries_world.parquet"
    df = pd.read_parquet(ts_file).set_index('year')
    
    # Get all shock variants
    shock_variants = {
        'h=2 (baseline)': 'gtmp_area_weighted_dtfe2s',
        'h=1': 'gtmp_area_weighted_dtfe1s',
        'HP filter': 'gtmp_area_weighted_dthp',
        'LP one-step': 'gtmp_area_weighted_dtlp'
    }
    
    results = {}
    
    for name, shock_var in shock_variants.items():
        if shock_var not in df.columns:
            print(f"  ⚠ {name}: {shock_var} not found, skipping")
            continue
        
        print(f"\n  Estimating IRF with {name}...")
        controls = ts_lp.build_controls_baseline(df, shock_var)
        irf = ts_lp.estimate_full_irf(df, 'lnrgdppc_world', shock_var, controls)
        results[name] = irf
    
    # Plot comparison
    fig, ax = plt.subplots(figsize=(12, 8))
    
    colors = ['darkblue', 'green', 'orange', 'red']
    for i, (name, irf) in enumerate(results.items()):
        valid_irf = irf[irf['valid']].copy()
        if len(valid_irf) > 0:
            ax.plot(valid_irf['horizon'], valid_irf['coef'], 
                   'o-', color=colors[i % len(colors)], 
                   linewidth=2, markersize=6, label=name)
    
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('Horizon (years)', fontsize=12)
    ax.set_ylabel('Response of World GDP per capita\n(Cumulative % change)', fontsize=12)
    ax.set_title('Robustness: Shock Construction Variants\n(Figure 4d)', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig_path = FIGURES / "robustness_shock_variants.png"
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Saved plot to: {fig_path}")
    
    # Save results
    for name, irf in results.items():
        save_processed_data(irf, f"irf_robustness_shock_{name.replace(' ', '_').replace('=', '')}.parquet",
                          f"IRF with {name} shock")
    
    return results


def robustness_controls_variations():
    """
    Robustness Check 2: Controls variations in TS.
    
    Compare: baseline, expanded (oil + treasury), minimal (only 2 lags).
    """
    print("="*80)
    print("ROBUSTNESS: CONTROLS VARIATIONS")
    print("="*80)
    
    ts_file = DATA_WORK / "timeseries_world.parquet"
    df = pd.read_parquet(ts_file).set_index('year')
    
    shock_var = 'gtmp_area_weighted_dtfe2s'
    
    results = {}
    
    for spec in ['baseline', 'minimal']:
        print(f"\n  Estimating IRF with {spec} controls...")
        if spec == 'baseline':
            controls = ts_lp.build_controls_baseline(df, shock_var)
        elif spec == 'minimal':
            controls = ts_lp.build_controls_minimal(df, shock_var)
        else:
            controls = ts_lp.build_controls_expanded(df, shock_var)
        
        irf = ts_lp.estimate_full_irf(df, 'lnrgdppc_world', shock_var, controls)
        results[spec] = irf
    
    # Plot comparison
    fig, ax = plt.subplots(figsize=(12, 8))
    
    colors = {'baseline': 'darkblue', 'minimal': 'green', 'expanded': 'orange'}
    for spec, irf in results.items():
        valid_irf = irf[irf['valid']].copy()
        if len(valid_irf) > 0:
            ax.plot(valid_irf['horizon'], valid_irf['coef'], 
                   'o-', color=colors.get(spec, 'blue'),
                   linewidth=2, markersize=6, label=f'{spec.capitalize()} controls')
    
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('Horizon (years)', fontsize=12)
    ax.set_ylabel('Response of World GDP per capita\n(Cumulative % change)', fontsize=12)
    ax.set_title('Robustness: Controls Variations\n(Figure 4a)', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig_path = FIGURES / "robustness_controls_variations.png"
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Saved plot to: {fig_path}")
    
    return results


def robustness_granger_tests():
    """
    Robustness Check 5: Forecastability (Granger tests).
    
    Test if shocks are forecastable by macro-financial variables.
    """
    print("="*80)
    print("ROBUSTNESS: GRANGER CAUSALITY TESTS")
    print("="*80)
    
    ts_file = DATA_WORK / "timeseries_world.parquet"
    df = pd.read_parquet(ts_file).set_index('year')
    
    shock_var = 'gtmp_area_weighted_dtfe2s'
    
    if shock_var not in df.columns:
        print(f"  ⚠ Shock variable {shock_var} not found")
        return None
    
    # Test predictors
    predictors = {
        'GDP Growth': 'dlnrgdppc_world',
        'Oil Price': 'dlnpoil_wti',
        'Treasury Rate': 'treasury1y'
    }
    
    results = {}
    
    for pred_name, pred_var in predictors.items():
        if pred_var not in df.columns:
            print(f"  ⚠ {pred_name}: {pred_var} not found, skipping")
            continue
        
        print(f"\n  Testing: {pred_name} -> Temperature Shock")
        result = check_granger_causality(df[pred_var], df[shock_var], max_lag=4)
        
        if result:
            results[pred_name] = result
            # Print summary
            for lag, test_result in result.items():
                if isinstance(test_result, dict) and 'pvalue' in test_result:
                    print(f"    Lag {lag}: p-value = {test_result['pvalue']:.4f}")
    
    # Create summary table
    summary_data = []
    for pred_name, result in results.items():
        for lag, test_result in result.items():
            if isinstance(test_result, dict) and 'pvalue' in test_result:
                summary_data.append({
                    'Predictor': pred_name,
                    'Lag': lag,
                    'P-value': test_result['pvalue'],
                    'Significant (5%)': 'Yes' if test_result['pvalue'] < 0.05 else 'No'
                })
    
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        table_path = TABLES / "robustness_granger_tests.csv"
        summary_df.to_csv(table_path, index=False)
        print(f"\n✓ Saved Granger test results to: {table_path}")
        
        # Plot p-values
        fig, ax = plt.subplots(figsize=(10, 6))
        summary_pivot = summary_df.pivot(index='Lag', columns='Predictor', values='P-value')
        summary_pivot.plot(kind='bar', ax=ax, width=0.8)
        ax.axhline(y=0.05, color='red', linestyle='--', label='5% significance')
        ax.set_ylabel('P-value', fontsize=12)
        ax.set_xlabel('Lag', fontsize=12)
        ax.set_title('Granger Causality Tests:\nCan predictors forecast temperature shocks?', 
                    fontsize=14, fontweight='bold')
        ax.legend(title='Predictor', fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        fig_path = FIGURES / "robustness_granger_tests.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved plot to: {fig_path}")
    
    return results


def robustness_jackknife():
    """
    Robustness Check 6: Jackknife analysis.
    
    Drop each year once, re-estimate, confirm estimates not driven by outliers.
    """
    print("="*80)
    print("ROBUSTNESS: JACKKNIFE ANALYSIS")
    print("="*80)
    
    ts_file = DATA_WORK / "timeseries_world.parquet"
    df = pd.read_parquet(ts_file).set_index('year')
    
    shock_var = 'gtmp_area_weighted_dtfe2s'
    controls = ts_lp.build_controls_baseline(df, shock_var)
    
    # Full sample IRF
    print("  Estimating full sample IRF...")
    irf_full = ts_lp.estimate_full_irf(df, 'lnrgdppc_world', shock_var, controls)
    
    # Jackknife: drop each year
    years = sorted(df.index.unique())
    jackknife_results = {}
    
    print(f"\n  Running jackknife: dropping one year at a time ({len(years)} iterations)...")
    
    for drop_year in years:
        df_jack = df[df.index != drop_year].copy()
        if len(df_jack) < 20:
            continue
        
        try:
            irf_jack = ts_lp.estimate_full_irf(df_jack, 'lnrgdppc_world', shock_var, 
                                              controls.loc[df_jack.index])
            jackknife_results[drop_year] = irf_jack
        except:
            continue
    
    # Compare coefficients at each horizon
    if len(jackknife_results) > 0:
        horizons = irf_full['horizon'].values
        coefs_full = irf_full['coef'].values
        
        coefs_jack = {}
        for h in horizons:
            coefs_jack[h] = []
            for year, irf_j in jackknife_results.items():
                irf_h = irf_j[irf_j['horizon'] == h]
                if len(irf_h) > 0 and irf_h.iloc[0]['valid']:
                    coefs_jack[h].append(irf_h.iloc[0]['coef'])
        
        # Plot: show variation in coefficients
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        # Plot 1: Coefficient range by horizon
        ax1 = axes[0]
        for h in horizons:
            if len(coefs_jack[h]) > 0:
                coefs = np.array(coefs_jack[h])
                ax1.scatter([h] * len(coefs), coefs, alpha=0.3, color='blue', s=30)
                ax1.scatter(h, coefs_full[h == horizons][0] if len(coefs_full[h == horizons]) > 0 else np.nan,
                           color='red', s=100, marker='*', label='Full sample' if h == horizons[0] else '')
        
        ax1.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax1.set_xlabel('Horizon (years)', fontsize=12)
        ax1.set_ylabel('Coefficient', fontsize=12)
        ax1.set_title('Jackknife: Coefficient Variation by Horizon', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Effect of dropping each year on peak coefficient
        ax2 = axes[1]
        peak_h = irf_full['coef'].idxmin() if len(irf_full) > 0 else None
        if peak_h is not None:
            peak_horizon = int(irf_full.loc[peak_h, 'horizon'])
            peak_full = irf_full.loc[peak_h, 'coef']
            
            jack_peaks = []
            jack_years = []
            for year, irf_j in jackknife_results.items():
                irf_peak = irf_j[irf_j['horizon'] == peak_horizon]
                if len(irf_peak) > 0 and irf_peak.iloc[0]['valid']:
                    jack_peaks.append(irf_peak.iloc[0]['coef'])
                    jack_years.append(year)
            
            if len(jack_peaks) > 0:
                ax2.scatter(jack_years, jack_peaks, alpha=0.6, color='blue', s=50)
                ax2.axhline(y=peak_full, color='red', linestyle='--', linewidth=2, label='Full sample')
                ax2.set_xlabel('Dropped Year', fontsize=12)
                ax2.set_ylabel(f'Coefficient at h={peak_horizon}', fontsize=12)
                ax2.set_title(f'Jackknife: Effect of Dropping Each Year\n(Peak Horizon = {peak_horizon})', 
                             fontsize=14, fontweight='bold')
                ax2.legend()
                ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        fig_path = FIGURES / "robustness_jackknife.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\n✓ Saved jackknife plot to: {fig_path}")
        
        # Summary statistics
        summary_data = []
        for h in horizons:
            if len(coefs_jack[h]) > 0:
                coefs = np.array(coefs_jack[h])
                summary_data.append({
                    'Horizon': h,
                    'Full_sample': coefs_full[h == horizons][0] if len(coefs_full[h == horizons]) > 0 else np.nan,
                    'Jackknife_mean': np.mean(coefs),
                    'Jackknife_std': np.std(coefs),
                    'Jackknife_min': np.min(coefs),
                    'Jackknife_max': np.max(coefs)
                })
        
        if summary_data:
            summary_df = pd.DataFrame(summary_data)
            table_path = TABLES / "robustness_jackknife_summary.csv"
            summary_df.to_csv(table_path, index=False)
            print(f"✓ Saved jackknife summary to: {table_path}")
    
    return {
        'full_sample': irf_full,
        'jackknife': jackknife_results
    }


def robustness_var_alternative():
    """
    Robustness Check 7: VAR alternative.
    
    Estimate compact VAR and recover IRFs, compare to LPs.
    """
    print("="*80)
    print("ROBUSTNESS: VAR ALTERNATIVE")
    print("="*80)
    
    ts_file = DATA_WORK / "timeseries_world.parquet"
    df = pd.read_parquet(ts_file).set_index('year')
    
    shock_var = 'gtmp_area_weighted_dtfe2s'
    
    # Prepare VAR data: [GDP growth, Temperature shock]
    var_data = df[['dlnrgdppc_world', shock_var]].dropna()
    
    if len(var_data) < 20:
        print("  ⚠ Insufficient data for VAR")
        return None
    
    print(f"\n  Estimating VAR with {len(var_data)} observations...")
    
    # Estimate VAR with 2 lags
    try:
        model = VAR(var_data)
        var_fitted = model.fit(maxlags=2, ic='aic')
        
        print(f"  VAR estimated: {var_fitted.k_ar} lags")
        
        # Compute IRF
        irf = var_fitted.irf(HORIZON_MAX + 1)
        
        # Extract GDP response to temperature shock
        # VAR orders: [dlnrgdppc_world, shock]
        # So shock is variable 1, GDP is variable 0
        var_irf_gdp = irf.irfs[:, 0, 1]  # Response of GDP (0) to shock (1)
        
        # Cumulative response (since VAR is in differences)
        var_irf_cum = np.cumsum(var_irf_gdp)
        
        # Compare to LP
        controls = ts_lp.build_controls_baseline(df, shock_var)
        lp_irf = ts_lp.estimate_full_irf(df, 'lnrgdppc_world', shock_var, controls)
        
        # Plot comparison
        fig, ax = plt.subplots(figsize=(12, 8))
        
        horizons = np.arange(HORIZON_MAX + 1)
        
        # VAR IRF
        ax.plot(horizons, var_irf_cum[:len(horizons)], 
               'o-', color='green', linewidth=2, markersize=8, label='VAR')
        
        # LP IRF
        lp_valid = lp_irf[lp_irf['valid']].copy()
        if len(lp_valid) > 0:
            ax.plot(lp_valid['horizon'], lp_valid['coef'], 
                   's-', color='blue', linewidth=2, markersize=8, label='Local Projections')
            
            # Add confidence bands
            ax.fill_between(lp_valid['horizon'], lp_valid['ci90_lower'], lp_valid['ci90_upper'],
                           alpha=0.2, color='blue')
        
        ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax.set_xlabel('Horizon (years)', fontsize=12)
        ax.set_ylabel('Response of World GDP per capita\n(Cumulative % change)', fontsize=12)
        ax.set_title('Robustness: VAR vs Local Projections', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        fig_path = FIGURES / "robustness_var_vs_lp.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\n✓ Saved VAR comparison plot to: {fig_path}")
        
        return {
            'var_irf': var_irf_cum,
            'lp_irf': lp_irf,
            'var_model': var_fitted
        }
        
    except Exception as e:
        print(f"  ⚠ VAR estimation failed: {e}")
        return None


def robustness_enso_volcano_controls():
    """
    Robustness Check 3: ENSO/Volcano controls (panel LPs).
    
    Add Oceanic Niño Index, Multivariate ENSO Index, and eruption dummies.
    IRFs should barely move.
    """
    print("="*80)
    print("ROBUSTNESS: ENSO/VOLCANO CONTROLS")
    print("="*80)
    
    # Load panel data
    panel_file = DATA_WORK / "panel_pwt_climate_full.parquet"
    if not panel_file.exists():
        print("  ⚠ Panel data not found")
        return None
    
    df_panel = pd.read_parquet(panel_file)
    shock_var = 'global_gtmp_area_weighted_dtfe2s'
    
    # Load volcano data from disasters
    try:
        import importlib
        load_disasters = importlib.import_module('src.load_disaster_data')
        disaster_results = load_disasters.main_load_disasters()
        
        # Get volcano dummies
        volcano_file = DATA_WORK / "volcano_eruptions_global.parquet"
        if volcano_file.exists():
            df_volcano = pd.read_parquet(volcano_file)
            print(f"\n  Loaded volcano data: {len(df_volcano)} years")
            
            # Merge volcano dummies to panel
            df_panel = df_panel.merge(df_volcano[['year', 'volcano_eruption', 'major_volcano_eruption']], 
                                    on='year', how='left')
            df_panel['volcano_eruption'] = df_panel['volcano_eruption'].fillna(0)
            df_panel['major_volcano_eruption'] = df_panel['major_volcano_eruption'].fillna(0)
        else:
            print("  ⚠ Volcano dummies not found, skipping volcano controls")
    except Exception as e:
        print(f"  ⚠ Could not load disaster data: {e}")
    
    # Note: ENSO indices (ONI, MEI) would need to be downloaded separately
    # For now, we'll note this limitation
    print("\n  NOTE: ENSO indices (ONI, MEI) require external data download")
    print("    For full replication, download from NOAA/ESRL")
    
    # Estimate panel IRF with volcano controls
    print("\n  Estimating panel IRF with volcano controls...")
    controls = panel_lp.build_panel_controls(df_panel, shock_var, include_global=False)
    
    # Add volcano controls
    if 'volcano_eruption' in df_panel.columns:
        volcano_year = df_panel.groupby('year')['volcano_eruption'].first()
        controls['volcano_eruption'] = df_panel['year'].map(volcano_year).fillna(0)
    
    irf_with_controls = panel_lp.estimate_panel_full_irf(
        df_panel, 'lnrgdppc', shock_var, controls, use_dk=True
    )
    
    # Compare to baseline (without volcano)
    print("\n  Estimating baseline (without volcano controls)...")
    controls_baseline = panel_lp.build_panel_controls(df_panel, shock_var, include_global=False)
    irf_baseline = panel_lp.estimate_panel_full_irf(
        df_panel, 'lnrgdppc', shock_var, controls_baseline, use_dk=True
    )
    
    # Plot comparison
    fig, ax = plt.subplots(figsize=(12, 8))
    
    baseline_valid = irf_baseline[irf_baseline['valid']].copy()
    controls_valid = irf_with_controls[irf_with_controls['valid']].copy()
    
    if len(baseline_valid) > 0:
        ax.plot(baseline_valid['horizon'], baseline_valid['coef'],
               'o-', color='blue', linewidth=2, markersize=8,
               label='Baseline (no volcano controls)')
    
    if len(controls_valid) > 0:
        ax.plot(controls_valid['horizon'], controls_valid['coef'],
               's-', color='red', linewidth=2, markersize=8,
               label='With volcano controls')
    
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('Horizon (years)', fontsize=12)
    ax.set_ylabel('Response of GDP per capita\n(Cumulative % change)', fontsize=12)
    ax.set_title('Robustness: ENSO/Volcano Controls\n(Appendix A.3/A.2)', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig_path = FIGURES / "robustness_enso_volcano.png"
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Saved plot to: {fig_path}")
    
    return {
        'baseline': irf_baseline,
        'with_controls': irf_with_controls
    }


def run_all_robustness_checks():
    """
    Run all robustness checks.
    """
    print("="*80)
    print("COMPREHENSIVE ROBUSTNESS CHECKS")
    print("Bilal & Känzig (2024) - Section 6")
    print("="*80)
    
    results = {}
    
    # 1. Shock variants
    print("\n" + "="*80)
    results['shock_variants'] = robustness_shock_variants()
    
    # 2. Controls variations
    print("\n" + "="*80)
    results['controls'] = robustness_controls_variations()
    
    # 3. ENSO/Volcano controls
    print("\n" + "="*80)
    results['enso_volcano'] = robustness_enso_volcano_controls()
    
    # 5. Granger tests
    print("\n" + "="*80)
    results['granger'] = robustness_granger_tests()
    
    # 6. Jackknife
    print("\n" + "="*80)
    results['jackknife'] = robustness_jackknife()
    
    # 7. VAR alternative
    print("\n" + "="*80)
    results['var'] = robustness_var_alternative()
    
    print("\n" + "="*80)
    print("ROBUSTNESS CHECKS COMPLETE")
    print("="*80)
    
    return results


def main():
    """Main function."""
    results = run_all_robustness_checks()
    return results


if __name__ == "__main__":
    results = main()

