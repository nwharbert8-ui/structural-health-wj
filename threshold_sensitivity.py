"""
Pipeline: SHM WJ Threshold Sensitivity Analysis
Author: Drake H. Harbert (D.H.H.)
Affiliation: Inner Architecture LLC, Canton, OH
ORCID: 0009-0007-7740-3616
Date: 2026-03-16
Description:
    Tests binary Jaccard threshold sensitivity at 0.2, 0.3, 0.4, 0.5 for both
    wind turbine and Hawk T1A datasets. Reports whether monotonic ordering and
    discrimination hold across all thresholds.

Dependencies: scipy, numpy, pandas
Input: Pre-computed correlation matrices from primary pipeline
Output: threshold_sensitivity_20260316.csv
"""

import os
import numpy as np
import pandas as pd
from scipy import stats

RANDOM_SEED = 42
FORCE_RECOMPUTE = True
np.random.seed(RANDOM_SEED)

BASE_DIR = r"G:\My Drive\inner_architecture_research\structural_health_wj"
RESULTS_DIR = os.path.join(BASE_DIR, "results")
HAWK_RESULTS_DIR = os.path.join(BASE_DIR, "hawk_results")

THRESHOLDS = [0.2, 0.3, 0.4, 0.5]


def compute_binary_jaccard(corr_A, corr_B, threshold):
    """Compute binary Jaccard at a given threshold."""
    n = corr_A.shape[0]
    idx = np.triu_indices(n, k=1)
    vA = corr_A.values[idx] if hasattr(corr_A, 'values') else corr_A[idx]
    vB = corr_B.values[idx] if hasattr(corr_B, 'values') else corr_B[idx]

    valid = ~(np.isnan(vA) | np.isnan(vB))
    vA = vA[valid]
    vB = vB[valid]

    eA = np.abs(vA) > threshold
    eB = np.abs(vB) > threshold
    intersection = np.sum(eA & eB)
    union = np.sum(eA | eB)

    return intersection / union if union > 0 else 1.0, np.sum(eA), np.sum(eB), intersection


def main():
    print("=" * 70)
    print("SHM WJ THRESHOLD SENSITIVITY ANALYSIS")
    print("=" * 70)

    results = []

    # ---- Wind Turbine ----
    print("\n--- Wind Turbine Dataset ---")
    healthy = pd.read_csv(os.path.join(RESULTS_DIR, "shm_corr_healthy_avg_20260315.csv"), index_col=0)

    for damage_key in ['6nm', '9nm', 'nobolt']:
        damaged = pd.read_csv(os.path.join(RESULTS_DIR, f"shm_corr_{damage_key}_avg_20260315.csv"), index_col=0)

        for thresh in THRESHOLDS:
            wj, n_edges_h, n_edges_d, n_shared = compute_binary_jaccard(healthy, damaged, thresh)
            results.append({
                'dataset': 'wind_turbine',
                'condition': damage_key,
                'threshold': thresh,
                'wj_binary': wj,
                'n_edges_healthy': n_edges_h,
                'n_edges_damaged': n_edges_d,
                'n_shared': n_shared
            })
            print(f"  {damage_key} @ |r|>{thresh}: WJ={wj:.3f} "
                  f"(edges: H={n_edges_h}, D={n_edges_d}, shared={n_shared})")

    # ---- Hawk T1A ----
    print("\n--- Hawk T1A Dataset ---")
    hawk_healthy = pd.read_csv(os.path.join(HAWK_RESULTS_DIR, "hawk_corr_healthy_avg.csv"), index_col=0)

    for hawk_file in os.listdir(HAWK_RESULTS_DIR):
        if hawk_file.startswith("hawk_corr_") and hawk_file != "hawk_corr_healthy_avg.csv":
            condition = hawk_file.replace("hawk_corr_", "").replace("_avg.csv", "").replace(".csv", "")
            hawk_damaged = pd.read_csv(os.path.join(HAWK_RESULTS_DIR, hawk_file), index_col=0)

            # Ensure matching columns
            common = sorted(set(hawk_healthy.columns) & set(hawk_damaged.columns))
            h = hawk_healthy.loc[common, common]
            d = hawk_damaged.loc[common, common]

            for thresh in THRESHOLDS:
                wj, n_edges_h, n_edges_d, n_shared = compute_binary_jaccard(h, d, thresh)
                results.append({
                    'dataset': 'hawk_t1a',
                    'condition': condition,
                    'threshold': thresh,
                    'wj_binary': wj,
                    'n_edges_healthy': n_edges_h,
                    'n_edges_damaged': n_edges_d,
                    'n_shared': n_shared
                })
                print(f"  {condition} @ |r|>{thresh}: WJ={wj:.3f} "
                      f"(edges: H={n_edges_h}, D={n_edges_d}, shared={n_shared})")

    # ---- Summary ----
    df = pd.DataFrame(results)
    outpath = os.path.join(RESULTS_DIR, "threshold_sensitivity_20260316.csv")
    df.to_csv(outpath, index=False)
    print(f"\nSaved: {outpath}")

    # Check monotonicity across thresholds for wind turbine
    print("\n--- Monotonicity Check (Wind Turbine) ---")
    for thresh in THRESHOLDS:
        sub = df[(df['dataset'] == 'wind_turbine') & (df['threshold'] == thresh)]
        wj_6 = sub[sub['condition'] == '6nm']['wj_binary'].values[0]
        wj_9 = sub[sub['condition'] == '9nm']['wj_binary'].values[0]
        wj_nb = sub[sub['condition'] == 'nobolt']['wj_binary'].values[0]
        monotonic = wj_6 <= wj_9 <= wj_nb or wj_6 >= wj_9 >= wj_nb
        print(f"  |r|>{thresh}: 6Nm={wj_6:.3f}, 9Nm={wj_9:.3f}, NoBolt={wj_nb:.3f} "
              f"{'MONOTONIC' if monotonic else 'NON-MONOTONIC'}")

    # Check discrimination across thresholds for Hawk
    print("\n--- Discrimination Check (Hawk T1A) ---")
    for thresh in THRESHOLDS:
        sub = df[(df['dataset'] == 'hawk_t1a') & (df['threshold'] == thresh)]
        if len(sub) >= 2:
            conditions = sub.sort_values('wj_binary')
            print(f"  |r|>{thresh}:")
            for _, row in conditions.iterrows():
                reorg = (1 - row['wj_binary']) * 100
                print(f"    {row['condition']}: WJ={row['wj_binary']:.3f} ({reorg:.1f}% reorganization)")

    print("\nDone.")


if __name__ == '__main__':
    main()
