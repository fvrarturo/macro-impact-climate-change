"""
Main execution script for Bilal & Känzig (2024) replication
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from data_loader import (load_micc_data, prepare_time_series_data,
                         analyze_data_availability, save_processed_data)
from config import MAIN_SAMPLE_START, MAIN_SAMPLE_END
import numpy as np
import pandas as pd

# Import analysis modules
import importlib
ts_lp_module = importlib.import_module('src.03_time_series_lp')
robustness_module = importlib.import_module('src.05_robustness')
figures_module = importlib.import_module('src.07_figures_tables')


def main():
    """
    Main execution function for full replication.
    """
    print("="*80)
    print("BILAL & KÄNZIG (2024) REPLICATION")
    print("The Macroeconomic Impact of Climate Change")
    print("="*80)
    
    # Step 1: Load and analyze data
    print("\n[STEP 1] Loading and analyzing data...")
    df, meta = load_micc_data()
    analyze_data_availability(df)
    
    # Step 2: Prepare time-series data
    print("\n[STEP 2] Preparing time-series data...")
    df_ts = prepare_time_series_data(df)
    
    # Step 3: Construct shocks (if needed)
    print("\n[STEP 3] Checking temperature shocks...")
    shock_vars = [c for c in df_ts.columns if 'dtfe' in c.lower()]
    if len(shock_vars) > 0:
        print(f"  Found pre-computed shocks: {shock_vars}")
        print("  Using existing shocks from data file.")
    else:
        print("  No shocks found. Constructing...")
        from src import 02_construct_shocks
        df_shocks = 02_construct_shocks.main_construct_shocks()
        # Merge shocks to df_ts
        for col in df_shocks.columns:
            df_ts[col] = df_shocks[col]
    
    # Step 4: Time-series local projections
    print("\n[STEP 4] Running time-series local projections...")
    results_ts = ts_lp_module.run_multiple_specifications()
    
    # Step 5: Robustness checks
    print("\n[STEP 5] Running robustness checks...")
    results_robustness = robustness_module.run_all_robustness_checks()
    
    # Step 6: Generate figures and tables
    print("\n[STEP 6] Generating figures and tables...")
    try:
        figures_module.generate_all_figures(results_ts, results_robustness, save=True)
    except Exception as e:
        print(f"Warning: Error generating figures: {e}")
        print("Continuing...")
    
    print("\n" + "="*80)
    print("REPLICATION COMPLETE")
    print("="*80)
    print("\nResults saved to:")
    print("  - output/figures/")
    print("  - output/tables/")
    print("  - data_work/")
    
    return {
        'time_series_results': results_ts,
        'robustness_results': results_robustness,
        'data': df_ts
    }


if __name__ == "__main__":
    results = main()

