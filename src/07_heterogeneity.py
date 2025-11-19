"""
Heterogeneity Analysis
Bilal & Känzig (2024) - Section 8

Split countries by baseline climate and income, re-estimate IRFs.
Expected: Larger impacts for middle-income and temperate countries.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from .config import HORIZON_MAX, DATA_WORK, OUTPUT, FIGURES, TABLES, MAIN_SAMPLE_START, MAIN_SAMPLE_END
from .data_loader import load_processed_data, save_processed_data
import importlib
panel_lp = importlib.import_module('src.04_panel_lp')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def split_by_climate(df_panel, temp_var='temp_baseline', 
                     percentiles=[33.33, 66.67]):
    """
    Split countries by baseline average temperature.
    
    Parameters
    ----------
    df_panel : DataFrame
        Panel data with baseline temperature
    temp_var : str
        Baseline temperature variable
    percentiles : list
        Percentile thresholds for splits (e.g., [33.33, 66.67] for terciles)
    
    Returns
    -------
    df_with_groups : DataFrame
        Panel data with climate_group column
    """
    df = df_panel.copy()
    
    if temp_var not in df.columns:
        print(f"  ⚠ Baseline temperature variable '{temp_var}' not found")
        print(f"    Available variables: {[c for c in df.columns if 'temp' in c.lower() or 'baseline' in c.lower()][:10]}")
        return df
    
    # Get country-level baseline temps (should be constant across years)
    country_temps = df.groupby('countrycode')[temp_var].first().dropna()
    
    if len(country_temps) == 0:
        print(f"  ⚠ No baseline temperature data found")
        return df
    
    # Compute percentile thresholds
    thresholds = np.percentile(country_temps, percentiles)
    
    print(f"\n  Climate split thresholds:")
    print(f"    {percentiles[0]}th percentile: {thresholds[0]:.2f}°C")
    print(f"    {percentiles[1]}th percentile: {thresholds[1]:.2f}°C")
    
    # Create groups
    def assign_group(temp):
        if pd.isna(temp):
            return 'Unknown'
        elif temp < thresholds[0]:
            return 'Cold'
        elif temp < thresholds[1]:
            return 'Temperate'
        else:
            return 'Hot'
    
    df['climate_group'] = df['countrycode'].map(country_temps).apply(assign_group)
    
    # Summary
    print(f"\n  Climate groups:")
    for group in ['Cold', 'Temperate', 'Hot']:
        n_countries = df[df['climate_group'] == group]['countrycode'].nunique()
        print(f"    {group}: {n_countries} countries")
    
    return df


def split_by_income(df_panel, income_var='rgdppc_baseline',
                    percentiles=[33.33, 66.67]):
    """
    Split countries by baseline income (PPP).
    
    Parameters
    ----------
    df_panel : DataFrame
        Panel data with baseline income
    income_var : str
        Baseline income variable
    percentiles : list
        Percentile thresholds
    
    Returns
    -------
    df_with_groups : DataFrame
        Panel data with income_group column
    """
    df = df_panel.copy()
    
    if income_var not in df.columns:
        print(f"  ⚠ Baseline income variable '{income_var}' not found")
        print(f"    Available variables: {[c for c in df.columns if 'income' in c.lower() or 'baseline' in c.lower() or 'rgdppc' in c.lower()][:10]}")
        return df
    
    # Get country-level baseline income
    country_income = df.groupby('countrycode')[income_var].first().dropna()
    
    if len(country_income) == 0:
        print(f"  ⚠ No baseline income data found")
        return df
    
    # Compute percentile thresholds
    thresholds = np.percentile(country_income, percentiles)
    
    print(f"\n  Income split thresholds:")
    print(f"    {percentiles[0]}th percentile: ${thresholds[0]:,.0f}")
    print(f"    {percentiles[1]}th percentile: ${thresholds[1]:,.0f}")
    
    # Create groups
    def assign_group(income):
        if pd.isna(income):
            return 'Unknown'
        elif income < thresholds[0]:
            return 'Poor'
        elif income < thresholds[1]:
            return 'Middle'
        else:
            return 'Rich'
    
    df['income_group'] = df['countrycode'].map(country_income).apply(assign_group)
    
    # Summary
    print(f"\n  Income groups:")
    for group in ['Poor', 'Middle', 'Rich']:
        n_countries = df[df['income_group'] == group]['countrycode'].nunique()
        print(f"    {group}: {n_countries} countries")
    
    return df


def estimate_heterogeneity_irfs(df_panel, split_var='climate_group', 
                                 shock_var='global_gtmp_area_weighted_dtfe2s'):
    """
    Estimate IRFs for each subgroup.
    
    Parameters
    ----------
    df_panel : DataFrame
        Panel data with grouping variable
    split_var : str
        Variable to split by ('climate_group' or 'income_group')
    shock_var : str
        Global shock variable
    
    Returns
    -------
    results : dict
        IRFs for each subgroup
    """
    if split_var not in df_panel.columns:
        print(f"  ⚠ Split variable '{split_var}' not found")
        return None
    
    groups = df_panel[split_var].dropna().unique()
    groups = [g for g in groups if g != 'Unknown']
    
    print(f"\nEstimating IRFs by {split_var}...")
    print(f"  Groups: {groups}")
    
    results = {}
    
    for group in groups:
        df_group = df_panel[df_panel[split_var] == group].copy()
        
        if len(df_group) < 100:
            print(f"  ⚠ {group}: insufficient data ({len(df_group)} observations)")
            continue
        
        print(f"\n  {group} ({df_group['countrycode'].nunique()} countries, {len(df_group):,} obs)...")
        
        # Build controls
        controls = panel_lp.build_panel_controls(df_group, shock_var, include_global=True)
        
        # Estimate IRF
        irf = panel_lp.estimate_panel_full_irf(
            df_group, 'lnrgdppc', shock_var, controls, use_dk=True
        )
        
        results[group] = irf
    
    return results


def plot_heterogeneity_irfs(results, split_name="Climate", save_path=None):
    """
    Plot IRFs for different subgroups.
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    colors = {'Cold': 'blue', 'Temperate': 'green', 'Hot': 'red',
              'Poor': 'purple', 'Middle': 'orange', 'Rich': 'brown'}
    
    for group, irf in results.items():
        valid_irf = irf[irf['valid']].copy()
        if len(valid_irf) > 0:
            color = colors.get(group, 'gray')
            ax.plot(valid_irf['horizon'], valid_irf['coef'],
                   'o-', color=color, linewidth=2, markersize=6, label=group)
            
            # Add confidence bands
            ax.fill_between(valid_irf['horizon'], 
                          valid_irf['ci90_lower'], valid_irf['ci90_upper'],
                          alpha=0.1, color=color)
    
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('Horizon (years)', fontsize=12)
    ax.set_ylabel('Response of GDP per capita\n(Cumulative % change)', fontsize=12)
    ax.set_title(f'Heterogeneity: IRFs by {split_name}', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved plot to: {save_path}")
    
    plt.close()


def run_heterogeneity_analysis():
    """
    Run complete heterogeneity analysis.
    """
    print("="*80)
    print("HETEROGENEITY ANALYSIS")
    print("Bilal & Känzig (2024) - Section 8")
    print("="*80)
    
    # Load panel data
    panel_file = DATA_WORK / "panel_pwt_climate_full.parquet"
    if not panel_file.exists():
        raise FileNotFoundError(f"Panel data not found: {panel_file}")
    
    print(f"\nLoading data from: {panel_file}")
    df = pd.read_parquet(panel_file)
    
    print(f"  Countries: {df['countrycode'].nunique()}")
    print(f"  Years: {df['year'].min():.0f} - {df['year'].max():.0f}")
    print(f"  Observations: {len(df):,}")
    
    shock_var = 'global_gtmp_area_weighted_dtfe2s'
    
    results = {}
    
    # 1. Climate heterogeneity
    print("\n" + "="*80)
    print("CLIMATE HETEROGENEITY")
    print("="*80)
    
    # Check for baseline temperature
    baseline_temp_vars = [c for c in df.columns if 'temp' in c.lower() and 'baseline' in c.lower()]
    if baseline_temp_vars:
        temp_var = baseline_temp_vars[0]
        print(f"\nUsing baseline temperature: {temp_var}")
        df_climate = split_by_climate(df, temp_var=temp_var)
        
        climate_irfs = estimate_heterogeneity_irfs(df_climate, 'climate_group', shock_var)
        
        if climate_irfs:
            results['climate'] = climate_irfs
            
            # Plot
            fig_path = FIGURES / "heterogeneity_by_climate.png"
            plot_heterogeneity_irfs(climate_irfs, "Climate", save_path=fig_path)
            
            # Save results
            for group, irf in climate_irfs.items():
                save_processed_data(irf, f"irf_heterogeneity_climate_{group.lower()}.parquet",
                                  f"IRF for {group} climate zone")
    else:
        print("\n  ⚠ No baseline temperature found - creating from 1957-1959 average...")
        # Try to create baseline from climate data
        if 'tmp' in df.columns:
            baseline_years = [1957, 1958, 1959]
            df_baseline = df[df['year'].isin(baseline_years)].groupby('countrycode')['tmp'].mean().reset_index()
            df_baseline.columns = ['countrycode', 'temp_baseline']
            df = df.merge(df_baseline, on='countrycode', how='left')
            
            df_climate = split_by_climate(df, temp_var='temp_baseline')
            climate_irfs = estimate_heterogeneity_irfs(df_climate, 'climate_group', shock_var)
            
            if climate_irfs:
                results['climate'] = climate_irfs
                fig_path = FIGURES / "heterogeneity_by_climate.png"
                plot_heterogeneity_irfs(climate_irfs, "Climate", save_path=fig_path)
    
    # 2. Income heterogeneity
    print("\n" + "="*80)
    print("INCOME HETEROGENEITY")
    print("="*80)
    
    # Check for baseline income
    baseline_income_vars = [c for c in df.columns if ('rgdppc' in c.lower() or 'income' in c.lower()) and 'baseline' in c.lower()]
    if baseline_income_vars:
        income_var = baseline_income_vars[0]
        print(f"\nUsing baseline income: {income_var}")
        df_income = split_by_income(df, income_var=income_var)
        
        income_irfs = estimate_heterogeneity_irfs(df_income, 'income_group', shock_var)
        
        if income_irfs:
            results['income'] = income_irfs
            
            # Plot
            fig_path = FIGURES / "heterogeneity_by_income.png"
            plot_heterogeneity_irfs(income_irfs, "Income", save_path=fig_path)
            
            # Save results
            for group, irf in income_irfs.items():
                save_processed_data(irf, f"irf_heterogeneity_income_{group.lower()}.parquet",
                                  f"IRF for {group} income group")
    else:
        print("\n  ⚠ No baseline income found - creating from 1957-1959 average...")
        if 'lnrgdppc' in df.columns:
            baseline_years = [1957, 1958, 1959]
            df_baseline = df[df['year'].isin(baseline_years)].groupby('countrycode')['lnrgdppc'].mean().reset_index()
            df_baseline['rgdppc_baseline'] = np.exp(df_baseline['lnrgdppc'])
            df_baseline = df_baseline[['countrycode', 'rgdppc_baseline']]
            df = df.merge(df_baseline, on='countrycode', how='left')
            
            df_income = split_by_income(df, income_var='rgdppc_baseline')
            income_irfs = estimate_heterogeneity_irfs(df_income, 'income_group', shock_var)
            
            if income_irfs:
                results['income'] = income_irfs
                fig_path = FIGURES / "heterogeneity_by_income.png"
                plot_heterogeneity_irfs(income_irfs, "Income", save_path=fig_path)
    
    # 3. Combined heterogeneity (climate × income)
    if 'climate_group' in df.columns and 'income_group' in df.columns:
        print("\n" + "="*80)
        print("COMBINED HETEROGENEITY (Climate × Income)")
        print("="*80)
        
        df['combined_group'] = df['climate_group'] + '_' + df['income_group']
        combined_groups = df['combined_group'].dropna().unique()
        combined_groups = [g for g in combined_groups if 'Unknown' not in g]
        
        print(f"\n  Combined groups: {combined_groups}")
        
        combined_irfs = estimate_heterogeneity_irfs(df, 'combined_group', shock_var)
        
        if combined_irfs:
            results['combined'] = combined_irfs
    
    print("\n" + "="*80)
    print("HETEROGENEITY ANALYSIS COMPLETE")
    print("="*80)
    
    return results


def main():
    """Main function."""
    results = run_heterogeneity_analysis()
    return results


if __name__ == "__main__":
    results = main()

