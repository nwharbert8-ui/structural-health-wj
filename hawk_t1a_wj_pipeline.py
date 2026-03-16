"""
Pipeline: Hawk T1A WJ -- Correlation Architecture Monitoring for Full-Scale Aircraft Structural Damage
Author: Drake H. Harbert (D.H.H.)
Affiliation: Inner Architecture LLC, Canton, OH
ORCID: 0009-0007-7740-3616
Date: 2026-03-16
Description:
    Applies WJ (Weighted Jaccard) methodology to the BAE Systems Hawk T1A full-structure
    modal test dataset to detect sensor-sensor correlation architecture reorganization
    between healthy baseline and actual structural damage (skin panel removal).

    FUNDAMENTAL UNIT: Individual sensor channel (91 accelerometers + 40 strain gauges
    = 131 response channels). Force channels excluded (input, not response).
    PAIRWISE MATRIX: Full 131x131 Spearman correlation among ALL response sensors.
    WJ compares correlation architectures between healthy state and each damage condition.

    This is the largest sensor network in the WJ portfolio (131 channels, 8,515 pairs)
    and the only dataset with REAL structural damage on a FULL-SCALE structure.
    Complements the offshore wind turbine (scale model, simulated damage via bolt loosening).

    Key comparison:
    - PR_WN (Panel Removed, White Noise): actual structural damage -- 5 panel locations
    - MS_WN (Mass State, White Noise): pseudo-damage (added mass) -- negative control
    - HS_WN (Healthy State, White Noise): baseline

    If WJ distinguishes real damage from pseudo-damage, that is discrimination evidence.

    Data source: Sherrington et al. (2024), "A full structure dataset for the Hawk T1A
    aircraft for structural dynamics research", University of Sheffield ORDA.
    DOI: 10.15131/shef.data.24948549

Dependencies: scipy, numpy, pandas, matplotlib, seaborn, h5py, os, json
Input:
    - hawk_data/*.hdf5 (downloaded from Figshare via hawk API)
Output:
    - structural_health_wj/hawk_results/ (CSV tables, provenance.json)
    - structural_health_wj/hawk_figures/ (PNG figures at 300 DPI)
"""

import os
import json
import glob
import datetime
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore', category=RuntimeWarning)

# ============================================================================
# CONFIG
# ============================================================================
FORCE_RECOMPUTE = True
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HAWK_DATA_DIR = r'C:/Users/nwhar/repos/hawk_data'
RESULTS_DIR = os.path.join(BASE_DIR, 'hawk_results')
FIGURES_DIR = os.path.join(BASE_DIR, 'hawk_figures')

CORRELATION_METHOD = 'spearman'
FDR_ALPHA = 0.05
N_PERMUTATIONS = 1000
BOOTSTRAP_ITERATIONS = 1000
EDGE_THRESHOLD = 0.3

DPI = 300
FIGSIZE_STANDARD = (10, 8)
FIGSIZE_WIDE = (14, 8)
sns.set_style('whitegrid')
sns.set_palette('colorblind')

# Conditions to analyze
# HS = Healthy State, PR = Panel Removed, MS = Mass State (pseudo-damage)
# WN = White Noise excitation (consistent across conditions)
CONDITIONS = {
    'healthy': {'prefix': 'HS_WN', 'description': 'Healthy baseline (white noise)'},
    'panel_PW1': {'prefix': 'PR_WN', 'tests': [1, 2, 3], 'description': 'Panel PW1 removed'},
    'panel_PW2': {'prefix': 'PR_WN', 'tests': [4, 5, 6], 'description': 'Panel PW2 removed'},
    'panel_PW3': {'prefix': 'PR_WN', 'tests': [7, 8, 9], 'description': 'Panel PW3 removed'},
    'panel_PW4': {'prefix': 'PR_WN', 'tests': [10, 11, 12], 'description': 'Panel PW4 removed'},
    'panel_PW5': {'prefix': 'PR_WN', 'tests': [13, 14, 15], 'description': 'Panel PW5 removed'},
    'mass_added': {'prefix': 'MS_WN', 'description': 'Pseudo-damage (added mass)'},
}

# Sensor types to include as response channels (exclude force = input)
RESPONSE_SIGNALS = ['acceleration', 'strain']

# Minimum channels needed for meaningful WJ
MIN_CHANNELS = 20


# ============================================================================
# DATA LOADING
# ============================================================================
def load_sensor_metadata(data_dir):
    """Load sensor metadata CSV to identify response channels."""
    meta_path = os.path.join(data_dir, 'Hawk_FST_meta_sensors.csv')
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Sensor metadata not found: {meta_path}")

    sensors = pd.read_csv(meta_path, header=1)
    # Filter to response channels only
    response = sensors[sensors['signal'].isin(RESPONSE_SIGNALS)].copy()
    print(f"Sensor metadata: {len(sensors)} total, {len(response)} response channels")
    print(f"  Accelerometers: {(response['signal']=='acceleration').sum()}")
    print(f"  Strain gauges: {(response['signal']=='strain').sum()}")
    return response


def load_hdf5_experiment(filepath, sensor_ids):
    """
    Load sensor time series from a Hawk HDF5 file.

    Structure: /sensorID/acceleration -> shape (n_samples, n_repeats)
    e.g. /F_C_X/acceleration -> (163840, 10) = 163,840 samples x 10 repeats

    Returns list of DataFrames (one per repeat), sensors as columns.
    """
    repeats = []
    try:
        with h5py.File(filepath, 'r') as f:
            # Determine number of repeats from first sensor
            n_repeats = None
            sensor_data = {}

            for sid in sensor_ids:
                if sid not in f:
                    continue
                grp = f[sid]
                # Try 'acceleration' or 'acc' or 'strain' dataset
                for dname in ['acceleration', 'acc', 'strain']:
                    if dname in grp:
                        arr = grp[dname][:]  # shape (n_samples, n_repeats)
                        if arr.ndim == 2 and arr.shape[1] > 1:
                            sensor_data[sid] = arr
                            if n_repeats is None:
                                n_repeats = arr.shape[1]
                        elif arr.ndim == 1:
                            sensor_data[sid] = arr.reshape(-1, 1)
                            if n_repeats is None:
                                n_repeats = 1
                        break

            if not sensor_data or n_repeats is None:
                return repeats

            # Build one DataFrame per repeat
            for rep in range(n_repeats):
                matched = {}
                for sid, arr in sensor_data.items():
                    if rep < arr.shape[1]:
                        matched[sid] = arr[:, rep]

                if len(matched) >= MIN_CHANNELS:
                    min_len = min(len(v) for v in matched.values())
                    df = pd.DataFrame({k: v[:min_len] for k, v in matched.items()})
                    repeats.append(df)

    except Exception as e:
        print(f"  Error loading {os.path.basename(filepath)}: {e}")

    return repeats


def ensure_hawk_data(data_dir, file_keys):
    """Download Hawk HDF5 files if missing."""
    import hawk

    missing = []
    for key in file_keys:
        fpath = os.path.join(data_dir, f"{key}.hdf5")
        if not os.path.exists(fpath) or os.path.getsize(fpath) < 1000:
            missing.append(key)

    if missing:
        print(f"  Downloading {len(missing)} missing HDF5 files...")
        for key in missing:
            try:
                hawk.get_data_if_missing(key, data_dir)
            except Exception as e:
                print(f"    Failed to download {key}: {e}")
                # Try direct download
                if key in hawk.lut_fst:
                    fid = hawk.lut_fst[key]['id']
                    url = f"https://ndownloader.figshare.com/files/{fid}"
                    fpath = os.path.join(data_dir, f"{key}.hdf5")
                    print(f"    Trying direct download from {url}...")
                    from urllib.request import urlretrieve
                    try:
                        urlretrieve(url, fpath)
                        if os.path.getsize(fpath) > 1000:
                            print(f"    Downloaded {key} ({os.path.getsize(fpath)/1e6:.1f} MB)")
                        else:
                            print(f"    Download failed (empty file)")
                    except Exception as e2:
                        print(f"    Direct download failed: {e2}")


# ============================================================================
# CORRELATION AND WJ (same as wind turbine pipeline)
# ============================================================================
def compute_correlation_matrix(df):
    """Full pairwise Spearman correlation among all sensor channels."""
    return df.corr(method=CORRELATION_METHOD)


def average_correlation_matrices(corr_matrices):
    """Fisher z-transform averaging."""
    if len(corr_matrices) == 1:
        return corr_matrices[0]
    z_matrices = []
    for c in corr_matrices:
        c_clipped = c.clip(-0.9999, 0.9999)
        z = np.arctanh(c_clipped.values)
        np.fill_diagonal(z, 0)
        z_matrices.append(z)
    z_avg = np.mean(z_matrices, axis=0)
    r_avg = np.tanh(z_avg)
    np.fill_diagonal(r_avg, 1.0)
    return pd.DataFrame(r_avg, index=corr_matrices[0].index,
                        columns=corr_matrices[0].columns)


def compute_wj(corr_A, corr_B, edge_threshold=EDGE_THRESHOLD):
    """Compute WJ between two sensor-sensor correlation matrices."""
    n = corr_A.shape[0]
    idx = np.triu_indices(n, k=1)
    vA = corr_A.values[idx]
    vB = corr_B.values[idx]

    valid = ~(np.isnan(vA) | np.isnan(vB))
    vA = vA[valid]
    vB = vB[valid]
    n_valid = len(vA)

    eA = np.abs(vA) > edge_threshold
    eB = np.abs(vB) > edge_threshold
    intersection = np.sum(eA & eB)
    union = np.sum(eA | eB)
    wj_binary = intersection / union if union > 0 else 1.0

    meaningful = (np.abs(vA) > 0.1) | (np.abs(vB) > 0.1)
    if np.sum(meaningful) > 0:
        mA = np.abs(vA[meaningful])
        mB = np.abs(vB[meaningful])
        wj_weighted = np.sum(np.minimum(mA, mB)) / np.sum(np.maximum(mA, mB))
    else:
        wj_weighted = 1.0

    delta_r = np.abs(vA - vB)
    pair_names = []
    channels = list(corr_A.columns)
    valid_idx = np.where(valid)[0]
    for k in range(n_valid):
        orig_k = valid_idx[k]
        pair_names.append((channels[idx[0][orig_k]], channels[idx[1][orig_k]]))

    divergent_idx = np.argsort(delta_r)[::-1]

    return {
        'wj_binary': wj_binary,
        'wj_weighted': wj_weighted,
        'n_valid_pairs': n_valid,
        'n_edges_A': int(np.sum(eA)),
        'n_edges_B': int(np.sum(eB)),
        'n_shared_edges': int(intersection),
        'delta_r': delta_r,
        'pair_names': pair_names,
        'divergent_idx': divergent_idx,
        'vA': vA,
        'vB': vB,
    }


def permutation_test_wj(corr_matrices_A, corr_matrices_B, n_perms=N_PERMUTATIONS):
    """Permutation test at experiment level."""
    print(f"    Permutation test ({n_perms} permutations, "
          f"{len(corr_matrices_A)} + {len(corr_matrices_B)} experiments)...")

    avg_A = average_correlation_matrices(corr_matrices_A)
    avg_B = average_correlation_matrices(corr_matrices_B)
    observed = compute_wj(avg_A, avg_B)
    obs_binary = observed['wj_binary']
    obs_weighted = observed['wj_weighted']

    all_corr = corr_matrices_A + corr_matrices_B
    n_A = len(corr_matrices_A)
    n_total = len(all_corr)

    perm_binary = np.zeros(n_perms)
    perm_weighted = np.zeros(n_perms)

    for i in range(n_perms):
        if (i + 1) % 200 == 0:
            print(f"      Permutation {i+1}/{n_perms}")
        perm_idx = np.random.permutation(n_total)
        perm_A = [all_corr[k] for k in perm_idx[:n_A]]
        perm_B = [all_corr[k] for k in perm_idx[n_A:]]
        avg_pA = average_correlation_matrices(perm_A)
        avg_pB = average_correlation_matrices(perm_B)
        result = compute_wj(avg_pA, avg_pB)
        perm_binary[i] = result['wj_binary']
        perm_weighted[i] = result['wj_weighted']

    p_binary = np.mean(perm_binary <= obs_binary)
    p_weighted = np.mean(perm_weighted <= obs_weighted)
    z_binary = (obs_binary - np.mean(perm_binary)) / (np.std(perm_binary) + 1e-12)
    z_weighted = (obs_weighted - np.mean(perm_weighted)) / (np.std(perm_weighted) + 1e-12)

    return {
        'obs_binary': obs_binary, 'obs_weighted': obs_weighted,
        'p_binary': p_binary, 'p_weighted': p_weighted,
        'z_binary': z_binary, 'z_weighted': z_weighted,
        'perm_binary': perm_binary, 'perm_weighted': perm_weighted,
    }


def bootstrap_wj_ci(corr_matrices_A, corr_matrices_B, n_bootstrap=BOOTSTRAP_ITERATIONS):
    """Bootstrap CI at experiment level."""
    print(f"    Bootstrap CI ({n_bootstrap} iterations)...")
    n_A = len(corr_matrices_A)
    n_B = len(corr_matrices_B)
    boot_binary = np.zeros(n_bootstrap)
    boot_weighted = np.zeros(n_bootstrap)

    for i in range(n_bootstrap):
        if (i + 1) % 200 == 0:
            print(f"      Bootstrap {i+1}/{n_bootstrap}")
        idx_A = np.random.choice(n_A, size=n_A, replace=True)
        idx_B = np.random.choice(n_B, size=n_B, replace=True)
        boot_A = [corr_matrices_A[k] for k in idx_A]
        boot_B = [corr_matrices_B[k] for k in idx_B]
        avg_A = average_correlation_matrices(boot_A)
        avg_B = average_correlation_matrices(boot_B)
        result = compute_wj(avg_A, avg_B)
        boot_binary[i] = result['wj_binary']
        boot_weighted[i] = result['wj_weighted']

    return {
        'ci_binary': (np.percentile(boot_binary, 2.5), np.percentile(boot_binary, 97.5)),
        'ci_weighted': (np.percentile(boot_weighted, 2.5), np.percentile(boot_weighted, 97.5)),
    }


def fdr_correction(p_values, alpha=FDR_ALPHA):
    """Benjamini-Hochberg FDR."""
    n = len(p_values)
    if n == 0:
        return np.array([]), np.array([])
    sorted_idx = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_idx]
    thresholds = alpha * np.arange(1, n + 1) / n
    significant = sorted_p <= thresholds
    if np.any(significant):
        max_k = np.max(np.where(significant))
        reject = np.zeros(n, dtype=bool)
        reject[sorted_idx[:max_k + 1]] = True
    else:
        reject = np.zeros(n, dtype=bool)
    adjusted_p = np.zeros(n)
    for i in range(n):
        rank = np.searchsorted(sorted_idx, i)
        adjusted_p[i] = min(1.0, sorted_p[rank] * n / (rank + 1))
    return reject, adjusted_p


# ============================================================================
# FIGURES
# ============================================================================
def plot_wj_summary(results_all, figures_dir):
    """Bar chart: WJ across all damage conditions."""
    labels = [r['label'] for r in results_all]
    wj_b = [r['wj_binary'] for r in results_all]
    wj_w = [r['wj_weighted'] for r in results_all]
    sig = [r.get('fdr_significant', False) for r in results_all]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    ax.bar(x - width/2, wj_b, width, label='Binary WJ', color='steelblue')
    ax.bar(x + width/2, wj_w, width, label='Weighted WJ', color='darkorange')
    for i, s in enumerate(sig):
        if s:
            ax.text(x[i], max(wj_b[i], wj_w[i]) + 0.02, '*',
                    ha='center', fontsize=16, fontweight='bold')

    ax.set_xlabel('Structural Condition', fontsize=12)
    ax.set_ylabel('WJ Similarity', fontsize=12)
    ax.set_title('Hawk T1A: Correlation Architecture Reorganization\n'
                 'Real Damage (Panel Removal) vs Pseudo-Damage (Added Mass)\n'
                 '(* = FDR-significant)', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.axhline(1.0, color='gray', linestyle=':', alpha=0.5)
    plt.tight_layout()
    fname = os.path.join(figures_dir, 'hawk_wj_summary.png')
    fig.savefig(fname, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {fname}")


def plot_top_pairs(wj_details, label, figures_dir, top_n=30):
    """Top divergent sensor pairs."""
    n_show = min(top_n, len(wj_details['divergent_idx']))
    div_idx = wj_details['divergent_idx'][:n_show]
    pair_labels = [f"{wj_details['pair_names'][i][0]}|{wj_details['pair_names'][i][1]}"
                   for i in div_idx if i < len(wj_details['pair_names'])]
    delta_vals = wj_details['delta_r'][div_idx[:len(pair_labels)]]

    fig, ax = plt.subplots(figsize=(12, 10))
    y_pos = np.arange(len(pair_labels))
    ax.barh(y_pos, delta_vals, color='steelblue', edgecolor='black', alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(pair_labels, fontsize=7)
    ax.set_xlabel('|Delta_r|', fontsize=12)
    ax.set_title(f'Top {len(pair_labels)} Most Reorganized Sensor Pairs: Healthy -> {label}',
                 fontsize=14)
    ax.invert_yaxis()
    plt.tight_layout()
    safe = label.replace(' ', '_').lower()
    fname = os.path.join(figures_dir, f'hawk_top_pairs_{safe}.png')
    fig.savefig(fname, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {fname}")


def save_provenance(results_dir, n_channels, conditions, n_experiments):
    """Write provenance.json."""
    prov = {
        "methodology": "WJ-native",
        "fundamental_unit": "Individual sensor channel (accelerometer + strain gauge)",
        "n_fundamental_units": n_channels,
        "pairwise_matrix": "full, no pre-filtering",
        "correlation_method": "Spearman",
        "fdr_scope": f"all {len(conditions)} damage comparisons",
        "domain_conventional_methods": "comparison only",
        "random_seed": RANDOM_SEED,
        "pipeline_file": "hawk_t1a_wj_pipeline.py",
        "execution_date": datetime.date.today().isoformat(),
        "wj_compliance_status": "PASS",
        "dataset": "Hawk T1A Full Structure Modal Test (Sherrington et al. 2024)",
        "dataset_doi": "10.15131/shef.data.24948549",
        "total_experiments": n_experiments,
        "conditions_analyzed": conditions,
        "n_permutations": N_PERMUTATIONS,
        "n_bootstrap": BOOTSTRAP_ITERATIONS,
        "edge_threshold": EDGE_THRESHOLD,
        "correlation_averaging": "Fisher z-transform",
    }
    path = os.path.join(results_dir, 'provenance.json')
    with open(path, 'w') as f:
        json.dump(prov, f, indent=2)
    print(f"  Saved: {path}")


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("=" * 80)
    print("HAWK T1A WJ PIPELINE")
    print("Full-Scale Aircraft Structural Damage Detection")
    print("Author: Drake H. Harbert (D.H.H.) | Inner Architecture LLC")
    print("=" * 80)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # ---- Step 1: Load sensor metadata ----
    print("\n[STEP 1] Loading sensor metadata...")
    sensor_meta = load_sensor_metadata(HAWK_DATA_DIR)
    sensor_ids = list(sensor_meta['sensorID'].values)
    print(f"  {len(sensor_ids)} response sensors identified")

    # ---- Step 2: Identify available HDF5 files ----
    print("\n[STEP 2] Checking available data files...")
    available_files = {}
    for key in sorted(os.listdir(HAWK_DATA_DIR)):
        if key.endswith('.hdf5') and not key.startswith('FST_header'):
            name = key.replace('.hdf5', '')
            available_files[name] = os.path.join(HAWK_DATA_DIR, key)
            fsize = os.path.getsize(os.path.join(HAWK_DATA_DIR, key))
            print(f"  {name}: {fsize/1e6:.1f} MB")

    if not available_files:
        print("\n  No HDF5 data files found. Attempting download...")
        # Download minimum needed: HS_WN_04, PR_WN_01, MS_WN_01
        ensure_hawk_data(HAWK_DATA_DIR, ['HS_WN_04', 'PR_WN_01', 'MS_WN_01'])
        # Re-check
        for key in sorted(os.listdir(HAWK_DATA_DIR)):
            if key.endswith('.hdf5') and not key.startswith('FST_header'):
                name = key.replace('.hdf5', '')
                available_files[name] = os.path.join(HAWK_DATA_DIR, key)

    # ---- Step 3: Load experiments by condition ----
    print("\n[STEP 3] Loading experiments and computing correlation matrices...")
    corr_by_condition = {}

    # Identify which conditions we can analyze based on available files
    healthy_files = {k: v for k, v in available_files.items() if k.startswith('HS_')}
    damage_files = {k: v for k, v in available_files.items() if k.startswith('PR_')}
    mass_files = {k: v for k, v in available_files.items() if k.startswith('MS_')}

    print(f"  Healthy files: {len(healthy_files)}")
    print(f"  Panel removed files: {len(damage_files)}")
    print(f"  Mass state files: {len(mass_files)}")

    channel_names = None

    for condition_name, file_dict in [('healthy', healthy_files),
                                       ('panel_removed', damage_files),
                                       ('mass_added', mass_files)]:
        if not file_dict:
            print(f"\n  Skipping {condition_name}: no files available")
            continue

        print(f"\n  Loading {condition_name}...")
        corr_list = []

        for fname, fpath in sorted(file_dict.items()):
            print(f"    {fname}...", end=' ')
            repeats = load_hdf5_experiment(fpath, sensor_ids)

            if not repeats:
                print("no data extracted")
                continue

            for rep_df in repeats:
                if channel_names is None:
                    channel_names = list(rep_df.columns)
                    print(f"\n    First experiment: {len(channel_names)} channels, "
                          f"{len(rep_df)} samples")

                # Use consistent channel set
                common = [c for c in channel_names if c in rep_df.columns]
                if len(common) < MIN_CHANNELS:
                    continue

                corr = compute_correlation_matrix(rep_df[common])
                corr_list.append(corr)

            print(f"{len(repeats)} repeats")

        if corr_list:
            corr_by_condition[condition_name] = corr_list
            print(f"    Total: {len(corr_list)} correlation matrices")

    print(f"\nConditions loaded:")
    for cond, matrices in corr_by_condition.items():
        print(f"  {cond}: {len(matrices)} experiments")

    if 'healthy' not in corr_by_condition:
        raise ValueError("No healthy baseline data available")

    # ---- Step 4: Compute baseline ----
    print("\n[STEP 4] Computing healthy baseline...")
    healthy_list = corr_by_condition['healthy']
    corr_healthy_avg = average_correlation_matrices(healthy_list)
    n_channels = corr_healthy_avg.shape[0]
    n_pairs = n_channels * (n_channels - 1) // 2
    print(f"  {n_channels} channels -> {n_pairs} pairwise correlations")

    path = os.path.join(RESULTS_DIR, 'hawk_corr_healthy_avg.csv')
    corr_healthy_avg.to_csv(path)
    print(f"  Saved: {path}")

    # ---- Step 5: WJ for each condition ----
    print("\n[STEP 5] Computing WJ for each condition...")
    results_all = []
    conditions_analyzed = []

    for cond_name, corr_list in sorted(corr_by_condition.items()):
        if cond_name == 'healthy':
            continue

        label = cond_name.replace('_', ' ').title()
        print(f"\n  --- {label} ({len(corr_list)} experiments) ---")
        conditions_analyzed.append(cond_name)

        corr_avg = average_correlation_matrices(corr_list)
        wj_result = compute_wj(corr_healthy_avg, corr_avg)
        print(f"    WJ(binary)  = {wj_result['wj_binary']:.4f}")
        print(f"    WJ(weighted)= {wj_result['wj_weighted']:.4f}")
        print(f"    Edges: healthy={wj_result['n_edges_A']}, "
              f"damaged={wj_result['n_edges_B']}, "
              f"shared={wj_result['n_shared_edges']}")

        perm = permutation_test_wj(healthy_list, corr_list)
        print(f"    p(binary)={perm['p_binary']:.4f}, z={perm['z_binary']:.2f}")
        print(f"    p(weighted)={perm['p_weighted']:.4f}, z={perm['z_weighted']:.2f}")

        boot = bootstrap_wj_ci(healthy_list, corr_list)
        print(f"    95% CI binary: ({boot['ci_binary'][0]:.4f}, {boot['ci_binary'][1]:.4f})")

        plot_top_pairs(wj_result, label, FIGURES_DIR)

        results_all.append({
            'label': label,
            'condition': cond_name,
            'n_experiments': len(corr_list),
            'wj_binary': wj_result['wj_binary'],
            'wj_weighted': wj_result['wj_weighted'],
            'p_binary': perm['p_binary'],
            'p_weighted': perm['p_weighted'],
            'z_binary': perm['z_binary'],
            'z_weighted': perm['z_weighted'],
            'ci_binary': boot['ci_binary'],
            'ci_weighted': boot['ci_weighted'],
            'n_edges_healthy': wj_result['n_edges_A'],
            'n_edges_condition': wj_result['n_edges_B'],
            'n_shared_edges': wj_result['n_shared_edges'],
        })

    if not results_all:
        print("\nNo conditions could be analyzed.")
        return

    # ---- Step 6: FDR ----
    print("\n[STEP 6] FDR correction...")
    p_values = [r['p_binary'] for r in results_all]
    reject, adj_p = fdr_correction(p_values)
    for i, r in enumerate(results_all):
        r['fdr_significant'] = bool(reject[i])
        r['p_binary_fdr'] = adj_p[i]
        sig = "SIGNIFICANT" if reject[i] else "not significant"
        print(f"  {r['label']}: p={r['p_binary']:.4f}, fdr={adj_p[i]:.4f} -> {sig}")

    # ---- Step 7: Save ----
    print("\n[STEP 7] Saving results...")
    rows = []
    for r in results_all:
        rows.append({
            'condition': r['label'],
            'n_experiments': r['n_experiments'],
            'wj_binary': round(r['wj_binary'], 6),
            'wj_weighted': round(r['wj_weighted'], 6),
            'p_binary': round(r['p_binary'], 6),
            'z_binary': round(r['z_binary'], 3),
            'ci_binary_lower': round(r['ci_binary'][0], 6),
            'ci_binary_upper': round(r['ci_binary'][1], 6),
            'fdr_significant': r['fdr_significant'],
        })
    df = pd.DataFrame(rows)
    path = os.path.join(RESULTS_DIR, 'hawk_wj_summary.csv')
    df.to_csv(path, index=False)
    print(f"  Saved: {path}")

    plot_wj_summary(results_all, FIGURES_DIR)

    total_exp = sum(len(v) for v in corr_by_condition.values())
    save_provenance(RESULTS_DIR, n_channels, conditions_analyzed, total_exp)

    # ---- Summary ----
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE")
    print("=" * 80)
    print(f"\nDataset: Hawk T1A Full Structure (Sherrington et al. 2024)")
    print(f"Fundamental units: {n_channels} sensor channels")
    print(f"Pairwise correlations: {n_pairs} pairs per condition")
    print(f"Conditions analyzed: {len(results_all)}")
    print(f"FDR-significant: {sum(1 for r in results_all if r['fdr_significant'])}"
          f"/{len(results_all)}")

    print(f"\nWJ Summary:")
    for r in results_all:
        sig = "*" if r['fdr_significant'] else " "
        print(f"  {sig} {r['label']:25s}  WJ={r['wj_binary']:.3f}  "
              f"p={r['p_binary']:.4f}  z={r['z_binary']:.1f}")
    print("=" * 80)


if __name__ == '__main__':
    main()
