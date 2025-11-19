"""
Full Replication Script
Bilal & Känzig (2024)

This script orchestrates the complete replication:
1. Data processing pipeline
2. Time-series local projections
3. Panel local projections
4. Robustness checks
5. Heterogeneity analysis
6. Figures and tables
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import DATA_WORK, OUTPUT
from src.data_loader import load_processed_data, save_processed_data
# Import modules with numeric prefixes
import importlib
pipeline = importlib.import_module('src.00_data_pipeline')
ts_lp = importlib.import_module('src.03_time_series_lp')
panel_lp = importlib.import_module('src.04_panel_lp')
robustness = importlib.import_module('src.05_robustness')
heterogeneity = importlib.import_module('src.06_heterogeneity')
figures = importlib.import_module('src.07_figures_tables')


def run_full_replication():
    """
    Run complete replication of Bilal & Känzig (2024).
    """
    print("="*80)
    print("BILAL & KÄNZIG (2024) - FULL REPLICATION")
    print("="*80)
    
    # ============================================================
    # STEP 1: Data Processing Pipeline
    # ============================================================
    print("\n" + "="*80)
    print("STEP 1: DATA PROCESSING PIPELINE")
    print("="*80)
    
    try:
        results_data = pipeline.create_complete_dataset()
        print("\n✓ Data pipeline complete!")
    except Exception as e:
        print(f"\n❌ Data pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # ============================================================
    # STEP 2: Time-Series Local Projections
    # ============================================================
    print("\n" + "="*80)
    print("STEP 2: TIME-SERIES LOCAL PROJECTIONS")
    print("="*80)
    
    try:
        # Load time-series data
        ts_file = DATA_WORK / "timeseries_world.parquet"
        if ts_file.exists():
            df_ts = load_processed_data(ts_file.name)
            df_ts = df_ts.set_index('year')
            
            # Identify shock variable
            shock_vars = [c for c in df_ts.columns if 'dtfe2s' in c or ('shock' in c.lower() and 'global' in c.lower())]
            if shock_vars:
                shock_var = shock_vars[0]
            else:
                shock_var = 'gtmp_area_weighted_dtfe2s'  # Default
            
            print(f"\n  Using shock: {shock_var}")
            print(f"  Outcome: lnrgdppc_world or dlnrgdppc_world")
            
            # Build controls
            controls_baseline = ts_lp.build_controls_baseline(df_ts, shock_var)
            
            # Estimate IRF
            print("\n  Estimating baseline IRF...")
            irf_ts = ts_lp.estimate_full_irf(
                df_ts,
                outcome_var='dlnrgdppc_world' if 'dlnrgdppc_world' in df_ts.columns else 'lnrgdppc_world',
                shock_var=shock_var,
                controls_df=controls_baseline,
                inference='hac'
            )
            
            # Save results
            save_processed_data(irf_ts, 'irf_timeseries_baseline.parquet',
                              "Time-series IRF (baseline)")
            print("\n✓ Time-series LPs complete!")
        else:
            print(f"  ⚠ Time-series data not found: {ts_file}")
            print("  Skipping time-series analysis...")
            irf_ts = None
    except Exception as e:
        print(f"\n❌ Time-series LPs failed: {e}")
        import traceback
        traceback.print_exc()
        irf_ts = None
    
    # ============================================================
    # STEP 3: Panel Local Projections
    # ============================================================
    print("\n" + "="*80)
    print("STEP 3: PANEL LOCAL PROJECTIONS")
    print("="*80)
    
    try:
        # Load panel data
        panel_file = DATA_WORK / "panel_pwt_climate_full.parquet"
        if panel_file.exists():
            df_panel = load_processed_data(panel_file.name)
            
            # Identify shock variable
            global_shock_vars = [c for c in df_panel.columns if 'global' in c.lower() and ('dtfe2s' in c or 'shock' in c.lower())]
            if global_shock_vars:
                shock_var_panel = global_shock_vars[0]
            else:
                shock_var_panel = 'global_gtmp_area_weighted_dtfe2s'
            
            print(f"\n  Using shock: {shock_var_panel}")
            print(f"  Outcome: lnrgdppc")
            
            # Build controls
            controls_panel = panel_lp.build_panel_controls(df_panel, shock_var_panel)
            
            # Estimate IRF
            print("\n  Estimating panel IRF...")
            irf_panel = panel_lp.estimate_panel_full_irf(
                df_panel,
                outcome_var='lnrgdppc',
                shock_var=shock_var_panel,
                controls_df=controls_panel,
                use_dk=True
            )
            
            # Save results
            save_processed_data(irf_panel, 'irf_panel_baseline.parquet',
                              "Panel IRF (baseline)")
            print("\n✓ Panel LPs complete!")
        else:
            print(f"  ⚠ Panel data not found: {panel_file}")
            print("  Skipping panel analysis...")
            irf_panel = None
    except Exception as e:
        print(f"\n❌ Panel LPs failed: {e}")
        import traceback
        traceback.print_exc()
        irf_panel = None
    
    # ============================================================
    # STEP 4: Robustness Checks
    # ============================================================
    print("\n" + "="*80)
    print("STEP 4: ROBUSTNESS CHECKS")
    print("="*80)
    
    try:
        if irf_ts is not None:
            print("\n  Running robustness checks...")
            robustness_results = robustness.run_all_robustness_checks(df_ts, shock_var)
            print("\n✓ Robustness checks complete!")
        else:
            print("  ⚠ Skipping robustness (time-series data unavailable)")
            robustness_results = None
    except Exception as e:
        print(f"\n❌ Robustness checks failed: {e}")
        import traceback
        traceback.print_exc()
        robustness_results = None
    
    # ============================================================
    # STEP 5: Heterogeneity Analysis
    # ============================================================
    print("\n" + "="*80)
    print("STEP 5: HETEROGENEITY ANALYSIS")
    print("="*80)
    
    try:
        if irf_panel is not None and panel_file.exists():
            df_panel = load_processed_data(panel_file.name)
            print("\n  Running heterogeneity analysis...")
            het_results = heterogeneity.run_heterogeneity_analysis(df_panel, shock_var_panel)
            print("\n✓ Heterogeneity analysis complete!")
        else:
            print("  ⚠ Skipping heterogeneity (panel data unavailable)")
            het_results = None
    except Exception as e:
        print(f"\n❌ Heterogeneity analysis failed: {e}")
        import traceback
        traceback.print_exc()
        het_results = None
    
    # ============================================================
    # STEP 6: Generate Figures and Tables
    # ============================================================
    print("\n" + "="*80)
    print("STEP 6: GENERATE FIGURES AND TABLES")
    print("="*80)
    
    try:
        print("\n  Generating figures...")
        figures.generate_all_figures(
            irf_ts=irf_ts,
            irf_panel=irf_panel,
            robustness=robustness_results,
            heterogeneity=het_results
        )
        print("\n✓ Figures and tables complete!")
    except Exception as e:
        print(f"\n❌ Figure generation failed: {e}")
        import traceback
        traceback.print_exc()
    
    # ============================================================
    # SUMMARY
    # ============================================================
    print("\n" + "="*80)
    print("REPLICATION COMPLETE")
    print("="*80)
    
    print(f"\n✓ Outputs saved to:")
    print(f"  - Data: {DATA_WORK}")
    print(f"  - Figures: {OUTPUT / 'figures'}")
    print(f"  - Tables: {OUTPUT / 'tables'}")
    
    return {
        'data': results_data,
        'timeseries_irf': irf_ts,
        'panel_irf': irf_panel,
        'robustness': robustness_results,
        'heterogeneity': het_results
    }


if __name__ == "__main__":
    results = run_full_replication()

