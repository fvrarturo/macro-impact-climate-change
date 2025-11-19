"""
Diagnostics and Validation
Extension of Bilal & Känzig (2024)

Per Extension Section 7:
- Correlation matrices
- Multicollinearity (VIF)
- Placebo pre-trends
- Residual spatial correlation
- Cross-validation
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

from .config import DATA_WORK, OUTPUT, FIGURES, TABLES
from .data_loader import load_processed_data, save_processed_data

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def compute_correlation_matrix(df, var_list, save_path=None):
    """
    Compute correlation matrix for climate and event variables.
    
    Per Extension Section 7: Correlation matrices across climate variables.
    """
    print("="*80)
    print("CORRELATION MATRIX")
    print("="*80)
    
    df_clean = df[var_list].dropna()
    
    if len(df_clean) == 0:
        print("  ⚠ No data available after dropping NaN")
        return None
    
    corr_matrix = df_clean.corr()
    
    print(f"\n  Variables: {len(var_list)}")
    print(f"  Observations: {len(df_clean):,}")
    
    # Plot heatmap
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title('Correlation Matrix: Climate & Event Variables', 
                fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Saved correlation matrix to: {save_path}")
    
    plt.close()
    
    # Save correlation matrix
    save_processed_data(corr_matrix, 'correlation_matrix_climate_events.parquet',
                       "Correlation matrix for climate and event variables")
    
    return corr_matrix


def compute_vif(df, var_list, outcome_var=None):
    """
    Compute Variance Inflation Factor (VIF) for multicollinearity.
    
    Per Extension Section 7: Multicollinearity checks (VIF).
    """
    print("="*80)
    print("VARIANCE INFLATION FACTOR (VIF)")
    print("="*80)
    
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    
    df_clean = df[var_list].dropna()
    
    if len(df_clean) < len(var_list) + 10:
        print("  ⚠ Insufficient data for VIF computation")
        return None
    
    # Compute VIF
    vif_data = df_clean[var_list].values
    vif_scores = []
    
    for i, var in enumerate(var_list):
        vif = variance_inflation_factor(vif_data, i)
        vif_scores.append({
            'variable': var,
            'vif': vif
        })
        print(f"  {var:20s}: VIF = {vif:6.2f}")
    
    df_vif = pd.DataFrame(vif_scores)
    
    # Threshold: VIF > 10 indicates severe multicollinearity
    high_vif = df_vif[df_vif['vif'] > 10]
    if len(high_vif) > 0:
        print(f"\n  ⚠ Variables with VIF > 10 (severe multicollinearity):")
        print(high_vif.to_string(index=False))
    else:
        print(f"\n  ✓ No severe multicollinearity detected (all VIF < 10)")
    
    save_processed_data(df_vif, 'vif_scores.parquet',
                       "VIF scores for climate/event variables")
    
    return df_vif


def test_placebo_pretrends(df_panel, shock_var, outcome_var='lnrgdppc',
                          country_id='countrycode', time_id='year', leads=[-2, -1]):
    """
    Test placebo pre-trends using lead terms.
    
    Per Extension Section 7: Placebo pre-trends (lead terms should be ≈ 0).
    
    Parameters
    ----------
    leads : list
        Lead horizons (negative = before shock)
    """
    print("="*80)
    print("PLACEBO PRE-TRENDS TEST")
    print("="*80)
    print(f"  Testing lead terms: {leads}")
    
    df = df_panel.copy().sort_values([country_id, time_id])
    
    results = []
    
    for lead in leads:
        # Create lead term
        df['shock_lead'] = df.groupby(country_id)[shock_var].shift(lead)
        df['y_base'] = df.groupby(country_id)[outcome_var].shift(1)
        df['y_future'] = df.groupby(country_id)[outcome_var].shift(-1)
        df['y_diff'] = df['y_future'] - df['y_base']
        
        df_clean = df[[country_id, time_id, 'y_diff', 'shock_lead']].dropna()
        
        if len(df_clean) < 50:
            results.append({
                'lead': lead, 'coef': np.nan, 'se': np.nan, 'pvalue': np.nan
            })
            continue
        
        # Regression
        from linearmodels import PanelOLS
        df_clean = df_clean.set_index([country_id, time_id])
        
        y = df_clean['y_diff']
        X = df_clean[['shock_lead']]
        
        try:
            model = PanelOLS(y, X, entity_effects=True).fit(
                cov_type='kernel', kernel='bartlett', bandwidth=4
            )
            
            coef = model.params.iloc[0]
            se = model.std_errors.iloc[0]
            pvalue = model.pvalues.iloc[0]
            
            results.append({
                'lead': lead,
                'coef': coef,
                'se': se,
                'pvalue': pvalue,
                'significant': pvalue < 0.1
            })
            
            sig_marker = '*' if pvalue < 0.1 else ''
            print(f"  Lead h={lead:2d}: θ = {coef:7.4f} (SE = {se:.4f}, p = {pvalue:.4f}){sig_marker}")
            
        except Exception as e:
            results.append({
                'lead': lead, 'coef': np.nan, 'se': np.nan, 'pvalue': np.nan
            })
    
    df_results = pd.DataFrame(results)
    
    # Plot
    if len(df_results) > 0 and not df_results['coef'].isna().all():
        fig, ax = plt.subplots(figsize=(10, 6))
        
        valid = df_results.dropna(subset=['coef'])
        ax.errorbar(valid['lead'], valid['coef'], yerr=1.96 * valid['se'],
                   fmt='o', capsize=5, capthick=2, markersize=8)
        ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax.axvline(x=0, color='red', linestyle=':', linewidth=1, alpha=0.5,
                  label='Shock timing')
        ax.set_xlabel('Lead (years before shock)', fontsize=12)
        ax.set_ylabel('Coefficient', fontsize=12)
        ax.set_title('Placebo Pre-Trends Test\n(Leads should be ≈ 0)', 
                    fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        fig_path = FIGURES / "diagnostics_placebo_pretrends.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\n✓ Saved plot to: {fig_path}")
    
    save_processed_data(df_results, 'placebo_pretrends_test.parquet',
                       "Placebo pre-trends test results")
    
    return df_results


def cross_validation_out_of_sample(df_panel, shock_var, outcome_var='lnrgdppc',
                                   country_id='countrycode', time_id='year',
                                   n_splits=5, horizon=5):
    """
    Cross-validation using holdout countries/time windows.
    
    Per Extension Section 7: Cross-validation using holdout countries or time windows.
    """
    print("="*80)
    print("CROSS-VALIDATION (OUT-OF-SAMPLE)")
    print("="*80)
    
    df = df_panel.copy().sort_values([country_id, time_id])
    
    # Prepare data
    df['y_base'] = df.groupby(country_id)[outcome_var].shift(1)
    df['y_future'] = df.groupby(country_id)[outcome_var].shift(-horizon)
    df['y_diff'] = df['y_future'] - df['y_base']
    
    df_clean = df[[country_id, time_id, 'y_diff', shock_var]].dropna()
    
    # Time-series split (by year)
    years = sorted(df_clean[time_id].unique())
    
    if len(years) < n_splits * 2:
        print(f"  ⚠ Insufficient years for {n_splits} splits")
        return None
    
    results = []
    
    # Time-based cross-validation
    tscv = TimeSeriesSplit(n_splits=n_splits)
    year_array = np.array(years)
    
    for fold, (train_idx, test_idx) in enumerate(tscv.split(year_array)):
        train_years = year_array[train_idx]
        test_years = year_array[test_idx]
        
        df_train = df_clean[df_clean[time_id].isin(train_years)]
        df_test = df_clean[df_clean[time_id].isin(test_years)]
        
        if len(df_train) < 50 or len(df_test) < 10:
            continue
        
        # Train model
        df_train_idx = df_train.set_index([country_id, time_id])
        y_train = df_train_idx['y_diff']
        X_train = df_train_idx[[shock_var]]
        
        try:
            from linearmodels import PanelOLS
            model = PanelOLS(y_train, X_train, entity_effects=True).fit()
            
            # Predict on test set
            df_test_idx = df_test.set_index([country_id, time_id])
            X_test = df_test_idx[[shock_var]]
            
            # Manual prediction (PanelOLS doesn't have predict method easily)
            coef = model.params.iloc[0]
            
            # Simple R² on test set
            y_test = df_test_idx['y_diff']
            y_pred = coef * X_test[shock_var]
            
            from sklearn.metrics import r2_score, mean_squared_error
            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            results.append({
                'fold': fold,
                'train_years': f"{train_years.min()}-{train_years.max()}",
                'test_years': f"{test_years.min()}-{test_years.max()}",
                'coef': coef,
                'r2_oos': r2,
                'rmse_oos': rmse,
                'n_train': len(df_train),
                'n_test': len(df_test)
            })
            
            print(f"  Fold {fold+1}: Train={train_years.min()}-{train_years.max()}, "
                  f"Test={test_years.min()}-{test_years.max()}, "
                  f"R²={r2:.4f}, RMSE={rmse:.4f}")
            
        except Exception as e:
            print(f"  ⚠ Fold {fold+1} failed: {e}")
    
    if results:
        df_cv = pd.DataFrame(results)
        
        print(f"\n  Cross-validation summary:")
        print(f"    Mean R² (OOS): {df_cv['r2_oos'].mean():.4f}")
        print(f"    Mean RMSE (OOS): {df_cv['rmse_oos'].mean():.4f}")
        
        save_processed_data(df_cv, 'cross_validation_results.parquet',
                           "Out-of-sample cross-validation results")
        
        return df_cv
    
    return None


def run_all_diagnostics():
    """
    Run all diagnostic tests.
    """
    print("="*80)
    print("COMPREHENSIVE DIAGNOSTICS")
    print("Extension of Bilal & Känzig (2024)")
    print("="*80)
    
    # Load local climate panel
    panel_file = DATA_WORK / "local_climate_panel.parquet"
    if not panel_file.exists():
        print(f"\n⚠ Local climate panel not found: {panel_file}")
        return None
    
    df = pd.read_parquet(panel_file)
    
    # 1. Correlation matrix
    print("\n" + "="*80)
    climate_vars = [c for c in df.columns if 'anom' in c.lower()]
    event_vars = [c for c in df.columns if any(x in c.lower() 
                for x in ['flood', 'storm', 'drought', 'earthquake', 'volcanic'])]
    
    var_list = climate_vars[:5] + event_vars[:5]  # Top 10 variables
    
    if len(var_list) > 0:
        corr_matrix = compute_correlation_matrix(
            df, var_list,
            save_path=FIGURES / "diagnostics_correlation_matrix.png"
        )
    
    # 2. VIF
    print("\n" + "="*80)
    if len(var_list) > 1:
        vif_scores = compute_vif(df, var_list)
    
    # 3. Placebo pre-trends
    print("\n" + "="*80)
    # Need to merge with shocks and GDP
    shock_file = DATA_WORK / "panel_pwt_climate_full.parquet"
    if shock_file.exists():
        df_shocks = pd.read_parquet(shock_file)
        df = df.merge(
            df_shocks[['countrycode', 'year', 'global_gtmp_area_weighted_dtfe2s', 'lnrgdppc']],
            on=['countrycode', 'year'],
            how='inner'
        )
        
        pretrend_results = test_placebo_pretrends(
            df, 'global_gtmp_area_weighted_dtfe2s'
        )
    
    # 4. Cross-validation
    print("\n" + "="*80)
    if shock_file.exists() and 'global_gtmp_area_weighted_dtfe2s' in df.columns:
        cv_results = cross_validation_out_of_sample(
            df, 'global_gtmp_area_weighted_dtfe2s'
        )
    
    print("\n" + "="*80)
    print("DIAGNOSTICS COMPLETE")
    print("="*80)
    
    return {
        'correlation': corr_matrix if 'corr_matrix' in locals() else None,
        'vif': vif_scores if 'vif_scores' in locals() else None,
        'pretrends': pretrend_results if 'pretrends' in locals() else None,
        'cross_validation': cv_results if 'cv_results' in locals() else None
    }


def main():
    """Main function."""
    results = run_all_diagnostics()
    return results


if __name__ == "__main__":
    results = main()

