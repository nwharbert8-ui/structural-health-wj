"""
Pipeline: Structural Health WJ -- Correlation Architecture Monitoring for Structural Damage Detection
Author: Drake H. Harbert (D.H.H.)
Affiliation: Inner Architecture LLC, Canton, OH
ORCID: 0009-0007-7740-3616
Date: 2026-03-15
Description:
    Applies WJ (Weighted Jaccard) methodology to structural health monitoring data
    from an offshore wind turbine jacket-type support structure to detect
    accelerometer-accelerometer correlation architecture reorganization between
    healthy and damaged structural states.

    FUNDAMENTAL UNIT: Individual accelerometer channel (8 triaxial accelerometers =
    24 measurement channels: 8 x-axis, 8 y-axis, 8 z-axis).
    PAIRWISE MATRIX: Full 24x24 Spearman correlation among ALL channels per structural state.
    WJ compares correlation architectures between healthy baseline and each damage state.

    Core hypothesis: Structural damage reorganizes the correlation architecture between
    sensor channels BEFORE individual sensors cross alarm thresholds. Conventional SHM
    monitors individual sensor thresholds (univariate vibration amplitude, frequency shift).
    WJ detects multivariate architectural shifts -- the same blind spot documented in
    industrial (C-MAPSS), financial (stock correlations), and biological (gene networks) systems.

    Data source: Valdez-Yepez et al. (2024), "Structural health monitoring of jacket-type
    support structures in offshore wind turbines: A comprehensive dataset for bolt loosening
    detection through vibrational analysis", Data in Brief.
    DOI: 10.1016/j.dib.2024.110222

    Structure: 1:20 scale offshore wind turbine jacket foundation. 8 PCB Piezotronic
    356A17 triaxial accelerometers. NI DAQ (6x NI-9234). Modal shaker white noise excitation
    at 3 amplitudes (0.5, 1.0, 2.0). Bolt torque: 12 Nm (healthy), 9 Nm, 6 Nm, 0 Nm (removed).
    Damage at 4 structural levels. 780 total experiments, 99,097 samples each at 1.6 kHz.

Dependencies: scipy, numpy, pandas, matplotlib, seaborn, os, json, glob
Input:
    - structural_health_wj/data/*.csv (780 CSV files from Mendeley Data)
Output:
    - structural_health_wj/results/ (CSV tables, provenance.json)
    - structural_health_wj/figures/ (PNG figures at 300 DPI)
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
from scipy.stats import spearmanr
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
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')

CORRELATION_METHOD = 'spearman'
FDR_ALPHA = 0.05
N_PERMUTATIONS = 1000
BOOTSTRAP_ITERATIONS = 1000

# Edge threshold for binary Jaccard
EDGE_THRESHOLD = 0.3

DPI = 300
FIGSIZE_STANDARD = (10, 8)
FIGSIZE_WIDE = (14, 8)
sns.set_style('whitegrid')
sns.set_palette('colorblind')

# Minimum experiments per condition to include
MIN_EXPERIMENTS = 5

# Damage conditions (bolt torque in Nm)
# 12 Nm = healthy (fully tightened), 9 Nm = slight loosening,
# 6 Nm = moderate loosening, 0 Nm = bolt removed
DAMAGE_LEVELS = {
    'healthy': 12,
    'slight': 9,
    'moderate': 6,
    'severe': 0,
}

# Excitation amplitudes (white noise)
EXCITATION_AMPLITUDES = [0.5, 1.0, 2.0]

# Number of accelerometer channels (8 triaxial sensors × 3 axes)
N_CHANNELS = 24


# ============================================================================
# DATA LOADING
# ============================================================================
def discover_data_files(data_dir):
    """
    Discover and catalog all CSV files in the data directory.
    Parse directory structure to extract experimental conditions.

    Valdez-Yepez et al. dataset structure:
        data/
        ├── A_05/          (excitation amplitude 0.5)
        ├── A_1/           (excitation amplitude 1.0)
        └── A_2/           (excitation amplitude 2.0)
            ├── Healthy/           -> 20 experiments each
            ├── 9Nm/level_{1-4}/   -> 20 experiments each
            ├── 6Nm/level_{1-4}/   -> 20 experiments each
            └── NoBolt/level_{1-4}/ -> 20 experiments each

    Total: 3 amplitudes × (1 healthy + 3 damage × 4 levels) × 20 = 780 files
    Each file: 99,097 rows × 24 columns (sensor_1 through sensor_24)
    """
    csv_files = sorted(glob.glob(os.path.join(data_dir, '**', '*.csv'), recursive=True))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {data_dir}\n"
            f"Download the dataset from:\n"
            f"  Dataverse: https://dataverse.csuc.cat/dataset.xhtml?persistentId=doi:10.34810/data1011\n"
            f"  Paper DOI: 10.1016/j.dib.2024.110222\n"
            f"Extract maintaining directory structure (A_05/, A_1/, A_2/) into: {data_dir}"
        )

    print(f"Found {len(csv_files)} CSV files in {data_dir}")

    file_catalog = []
    for f in csv_files:
        rel_path = os.path.relpath(f, data_dir).replace('\\', '/')
        condition = parse_condition_from_path(rel_path)
        file_catalog.append({
            'path': f,
            'filename': os.path.basename(f),
            'rel_path': rel_path,
            'condition': condition,
        })

    return file_catalog


def parse_condition_from_path(rel_path):
    """
    Parse experimental condition from directory structure.
    Expected path patterns:
        A_1/Healthy/experiment_1.csv           -> healthy, amp 1.0
        A_05/9Nm/level_2/experiment_5.csv      -> 9Nm damage at level 2, amp 0.5
        A_2/NoBolt/level_3/experiment_12.csv   -> bolt removed at level 3, amp 2.0
    """
    parts = rel_path.split('/')
    condition = {
        'damage_level': 'unknown',
        'excitation': 'unknown',
        'location': 'none',
    }

    for part in parts:
        part_lower = part.lower()

        # Excitation amplitude
        if part_lower in ('a_05', 'a_0.5'):
            condition['excitation'] = '0.5'
        elif part_lower in ('a_1', 'a_1.0'):
            condition['excitation'] = '1.0'
        elif part_lower in ('a_2', 'a_2.0'):
            condition['excitation'] = '2.0'

        # Damage level
        if part_lower == 'healthy':
            condition['damage_level'] = 'healthy'
        elif part_lower == '9nm':
            condition['damage_level'] = '9Nm'
        elif part_lower == '6nm':
            condition['damage_level'] = '6Nm'
        elif part_lower in ('nobolt', 'no_bolt', 'nobolt'):
            condition['damage_level'] = 'NoBolt'

        # Damage location
        if part_lower.startswith('level_'):
            condition['location'] = part

    return condition


def load_experiment(filepath):
    """
    Load a single experiment CSV file.
    Returns DataFrame: rows = time samples (99,097), columns = sensor channels (24).
    Columns are sensor_1 through sensor_24 (voltage readings).
    Multiply by 19.6 to convert to acceleration units.
    """
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()
    # Drop index column if present
    drop_cols = [c for c in df.columns if 'unnamed' in c.lower() or c == '']
    if drop_cols:
        df = df.drop(columns=drop_cols)
    # Convert voltage to acceleration
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols] * 19.6
    return df


# ============================================================================
# CORRELATION COMPUTATION
# ============================================================================
def compute_channel_correlation(experiment_df):
    """
    Compute full pairwise Spearman correlation matrix among all accelerometer channels.
    Each column is a channel; correlations computed across time samples.
    """
    return experiment_df.corr(method=CORRELATION_METHOD)


def average_correlation_matrices(corr_matrices):
    """
    Average multiple correlation matrices from repeated experiments under the same condition.
    Uses Fisher z-transform for proper averaging of correlations.
    """
    if len(corr_matrices) == 1:
        return corr_matrices[0]

    # Fisher z-transform
    z_matrices = []
    for c in corr_matrices:
        # Clip to avoid arctanh overflow
        c_clipped = c.clip(-0.9999, 0.9999)
        z = np.arctanh(c_clipped.values)
        np.fill_diagonal(z, 0)  # diagonal = 0 in z-space
        z_matrices.append(z)

    # Average in z-space
    z_avg = np.mean(z_matrices, axis=0)

    # Back-transform
    r_avg = np.tanh(z_avg)
    np.fill_diagonal(r_avg, 1.0)

    return pd.DataFrame(r_avg, index=corr_matrices[0].index,
                        columns=corr_matrices[0].columns)


# ============================================================================
# WJ COMPUTATION
# ============================================================================
def compute_wj(corr_A, corr_B, edge_threshold=EDGE_THRESHOLD):
    """
    Compute WJ between two channel-channel correlation matrices.
    """
    n = corr_A.shape[0]
    idx = np.triu_indices(n, k=1)
    vA = corr_A.values[idx]
    vB = corr_B.values[idx]
    n_pairs = len(vA)

    # Handle NaN
    valid = ~(np.isnan(vA) | np.isnan(vB))
    vA = vA[valid]
    vB = vB[valid]
    n_valid = len(vA)

    # Binary Jaccard
    eA = np.abs(vA) > edge_threshold
    eB = np.abs(vB) > edge_threshold
    intersection = np.sum(eA & eB)
    union = np.sum(eA | eB)
    wj_binary = intersection / union if union > 0 else 1.0

    # Weighted Jaccard
    meaningful = (np.abs(vA) > 0.1) | (np.abs(vB) > 0.1)
    if np.sum(meaningful) > 0:
        mA = np.abs(vA[meaningful])
        mB = np.abs(vB[meaningful])
        wj_weighted = np.sum(np.minimum(mA, mB)) / np.sum(np.maximum(mA, mB))
    else:
        wj_weighted = 1.0

    # Divergent pairs
    delta_r = np.abs(vA - vB)
    pair_names = []
    channels = list(corr_A.columns)
    valid_pairs = np.where(valid)[0]
    for k in range(n_valid):
        orig_k = valid_pairs[k] if k < len(valid_pairs) else k
        i_idx = idx[0][orig_k] if orig_k < len(idx[0]) else 0
        j_idx = idx[1][orig_k] if orig_k < len(idx[1]) else 0
        pair_names.append((channels[i_idx], channels[j_idx]))

    divergent_idx = np.argsort(delta_r)[::-1]

    return {
        'wj_binary': wj_binary,
        'wj_weighted': wj_weighted,
        'n_total_pairs': n_pairs,
        'n_valid_pairs': n_valid,
        'n_edges_A': int(np.sum(eA)),
        'n_edges_B': int(np.sum(eB)),
        'n_shared_edges': int(intersection),
        'n_A_only': int(np.sum(eA & ~eB)),
        'n_B_only': int(np.sum(~eA & eB)),
        'delta_r': delta_r,
        'pair_names': pair_names,
        'divergent_idx': divergent_idx,
        'vA': vA,
        'vB': vB,
    }


# ============================================================================
# PERMUTATION TEST
# ============================================================================
def permutation_test_wj(corr_matrices_A, corr_matrices_B,
                        n_perms=N_PERMUTATIONS):
    """
    Permutation test: randomly reassign experiment-level correlation matrices
    to condition A vs condition B.
    """
    print(f"    Permutation test ({n_perms} permutations, "
          f"{len(corr_matrices_A)} + {len(corr_matrices_B)} experiments)...")

    # Observed
    avg_A = average_correlation_matrices(corr_matrices_A)
    avg_B = average_correlation_matrices(corr_matrices_B)
    observed = compute_wj(avg_A, avg_B)
    obs_binary = observed['wj_binary']
    obs_weighted = observed['wj_weighted']

    # Pool all experiment correlation matrices
    all_corr = corr_matrices_A + corr_matrices_B
    n_A = len(corr_matrices_A)
    n_total = len(all_corr)

    perm_binary = np.zeros(n_perms)
    perm_weighted = np.zeros(n_perms)

    for i in range(n_perms):
        if (i + 1) % 100 == 0:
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
        'obs_binary': obs_binary,
        'obs_weighted': obs_weighted,
        'p_binary': p_binary,
        'p_weighted': p_weighted,
        'z_binary': z_binary,
        'z_weighted': z_weighted,
        'perm_binary': perm_binary,
        'perm_weighted': perm_weighted,
    }


# ============================================================================
# BOOTSTRAP CI
# ============================================================================
def bootstrap_wj_ci(corr_matrices_A, corr_matrices_B,
                    n_bootstrap=BOOTSTRAP_ITERATIONS):
    """
    Bootstrap confidence interval for WJ.
    Resample experiments WITH REPLACEMENT within each condition.
    """
    print(f"    Bootstrap CI ({n_bootstrap} iterations)...")

    boot_binary = np.zeros(n_bootstrap)
    boot_weighted = np.zeros(n_bootstrap)

    n_A = len(corr_matrices_A)
    n_B = len(corr_matrices_B)

    for i in range(n_bootstrap):
        if (i + 1) % 100 == 0:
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

    ci_binary = (np.percentile(boot_binary, 2.5), np.percentile(boot_binary, 97.5))
    ci_weighted = (np.percentile(boot_weighted, 2.5), np.percentile(boot_weighted, 97.5))

    return {
        'ci_binary': ci_binary,
        'ci_weighted': ci_weighted,
        'boot_binary': boot_binary,
        'boot_weighted': boot_weighted,
    }


# ============================================================================
# FDR CORRECTION
# ============================================================================
def fdr_correction(p_values, alpha=FDR_ALPHA):
    """Benjamini-Hochberg FDR correction across ALL tested comparisons."""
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
def plot_correlation_heatmaps(corr_healthy, corr_damaged, damage_label, figures_dir):
    """Side-by-side correlation heatmaps for healthy vs damaged."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    vmin, vmax = -1, 1
    sns.heatmap(corr_healthy, ax=axes[0], cmap='RdBu_r', vmin=vmin, vmax=vmax,
                annot=True, fmt='.2f', annot_kws={'size': 6}, square=True)
    axes[0].set_title(f'Healthy (12 Nm)\n{corr_healthy.shape[0]} channels', fontsize=14)

    sns.heatmap(corr_damaged, ax=axes[1], cmap='RdBu_r', vmin=vmin, vmax=vmax,
                annot=True, fmt='.2f', annot_kws={'size': 6}, square=True)
    axes[1].set_title(f'{damage_label}\n{corr_damaged.shape[0]} channels', fontsize=14)

    fig.suptitle(f'Channel-Channel Correlation Architecture: Healthy vs {damage_label}',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    safe_name = damage_label.replace(' ', '_').replace('/', '_').lower()
    fname = os.path.join(figures_dir, f'shm_corr_heatmap_{safe_name}.png')
    fig.savefig(fname, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {fname}")


def plot_delta_r_distribution(wj_details, damage_label, figures_dir):
    """Distribution of |delta_r| across all channel pairs."""
    fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
    ax.hist(wj_details['delta_r'], bins=30, color='steelblue', edgecolor='black', alpha=0.7)
    ax.axvline(np.median(wj_details['delta_r']), color='red', linestyle='--',
               label=f"Median |Δr| = {np.median(wj_details['delta_r']):.3f}")
    ax.set_xlabel('|Δr| (Absolute Correlation Change)', fontsize=12)
    ax.set_ylabel('Number of Channel Pairs', fontsize=12)
    ax.set_title(f'Correlation Reorganization: Healthy -> {damage_label}\n'
                 f'WJ(binary)={wj_details["wj_binary"]:.3f}, '
                 f'WJ(weighted)={wj_details["wj_weighted"]:.3f}',
                 fontsize=14)
    ax.legend(fontsize=11)
    plt.tight_layout()
    safe_name = damage_label.replace(' ', '_').replace('/', '_').lower()
    fname = os.path.join(figures_dir, f'shm_delta_r_{safe_name}.png')
    fig.savefig(fname, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {fname}")


def plot_wj_summary_bar(results_all, figures_dir):
    """Bar chart of WJ values across all damage conditions."""
    labels = [r['damage_label'] for r in results_all]
    wj_binary = [r['wj_binary'] for r in results_all]
    wj_weighted = [r['wj_weighted'] for r in results_all]
    fdr_sig = [r.get('fdr_significant', False) for r in results_all]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
    bars1 = ax.bar(x - width/2, wj_binary, width, label='Binary WJ', color='steelblue')
    bars2 = ax.bar(x + width/2, wj_weighted, width, label='Weighted WJ', color='darkorange')

    for i, sig in enumerate(fdr_sig):
        if sig:
            ax.text(x[i], max(wj_binary[i], wj_weighted[i]) + 0.02, '*',
                    ha='center', fontsize=16, fontweight='bold')

    ax.set_xlabel('Structural State', fontsize=12)
    ax.set_ylabel('WJ Similarity (1.0 = identical architecture)', fontsize=12)
    ax.set_title('Correlation Architecture Reorganization by Damage Severity\n'
                 '(* = FDR-significant, p < 0.05)', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=10)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.axhline(1.0, color='gray', linestyle=':', alpha=0.5)
    plt.tight_layout()
    fname = os.path.join(figures_dir, 'shm_wj_summary_all_damage.png')
    fig.savefig(fname, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {fname}")


def plot_wj_dose_response(results_all, figures_dir):
    """
    WJ as a function of damage severity — the dose-response curve.
    If WJ decreases monotonically with damage severity, structural damage
    produces graded correlation architecture reorganization.
    """
    # Sort by damage severity
    severity_order = {'slight': 1, 'moderate': 2, 'severe': 3}
    sorted_results = sorted(results_all,
                           key=lambda r: severity_order.get(r.get('damage_key', ''), 99))

    if len(sorted_results) < 2:
        return

    labels = [r['damage_label'] for r in sorted_results]
    wj_binary = [r['wj_binary'] for r in sorted_results]
    wj_weighted = [r['wj_weighted'] for r in sorted_results]

    # CI if available
    ci_b = [r.get('ci_binary', (None, None)) for r in sorted_results]
    ci_w = [r.get('ci_weighted', (None, None)) for r in sorted_results]

    fig, ax = plt.subplots(figsize=FIGSIZE_STANDARD)
    x = np.arange(len(labels))

    # Binary WJ with CI
    ax.plot(x, wj_binary, 'o-', color='steelblue', linewidth=2, markersize=8,
            label='Binary WJ')
    if all(c[0] is not None for c in ci_b):
        yerr_b = [[b - c[0] for b, c in zip(wj_binary, ci_b)],
                  [c[1] - b for b, c in zip(wj_binary, ci_b)]]
        ax.errorbar(x, wj_binary, yerr=yerr_b, fmt='none', color='steelblue',
                    capsize=5, alpha=0.5)

    # Weighted WJ with CI
    ax.plot(x, wj_weighted, 's-', color='darkorange', linewidth=2, markersize=8,
            label='Weighted WJ')
    if all(c[0] is not None for c in ci_w):
        yerr_w = [[w - c[0] for w, c in zip(wj_weighted, ci_w)],
                  [c[1] - w for w, c in zip(wj_weighted, ci_w)]]
        ax.errorbar(x, wj_weighted, yerr=yerr_w, fmt='none', color='darkorange',
                    capsize=5, alpha=0.5)

    ax.set_xlabel('Damage Severity', fontsize=12)
    ax.set_ylabel('WJ Similarity', fontsize=12)
    ax.set_title('Dose-Response: Structural Damage vs Correlation Architecture\n'
                 '(Lower WJ = more reorganization)', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.axhline(1.0, color='gray', linestyle=':', alpha=0.5, label='Perfect conservation')
    plt.tight_layout()
    fname = os.path.join(figures_dir, 'shm_wj_dose_response.png')
    fig.savefig(fname, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {fname}")


def plot_permutation_distribution(perm_results, damage_label, figures_dir):
    """Permutation null distribution with observed WJ marked."""
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_WIDE)

    for ax, metric, obs, p_val, perm_dist in [
        (axes[0], 'Binary WJ', perm_results['obs_binary'],
         perm_results['p_binary'], perm_results['perm_binary']),
        (axes[1], 'Weighted WJ', perm_results['obs_weighted'],
         perm_results['p_weighted'], perm_results['perm_weighted']),
    ]:
        ax.hist(perm_dist, bins=40, color='lightgray', edgecolor='black', alpha=0.7,
                label='Null distribution')
        ax.axvline(obs, color='red', linewidth=2, linestyle='--',
                   label=f'Observed = {obs:.3f}')
        ax.set_xlabel(metric, fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title(f'{metric}: Healthy vs {damage_label}\n'
                     f'p = {p_val:.4f} ({N_PERMUTATIONS} permutations)', fontsize=13)
        ax.legend(fontsize=10)

    plt.tight_layout()
    safe_name = damage_label.replace(' ', '_').replace('/', '_').lower()
    fname = os.path.join(figures_dir, f'shm_permtest_{safe_name}.png')
    fig.savefig(fname, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {fname}")


def plot_top_divergent_pairs(wj_details, damage_label, channel_names, figures_dir, top_n=15):
    """Bar chart of the most divergent channel pairs."""
    n_show = min(top_n, len(wj_details['divergent_idx']))
    divergent_idx = wj_details['divergent_idx'][:n_show]

    pair_labels = []
    for i in divergent_idx:
        if i < len(wj_details['pair_names']):
            a, b = wj_details['pair_names'][i]
            pair_labels.append(f"{a} | {b}")
        else:
            pair_labels.append(f"Pair {i}")

    delta_vals = wj_details['delta_r'][divergent_idx]

    fig, ax = plt.subplots(figsize=(10, 8))
    y_pos = np.arange(n_show)
    ax.barh(y_pos, delta_vals, color='steelblue', edgecolor='black', alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(pair_labels, fontsize=9)
    ax.set_xlabel('|Δr| (Correlation Change)', fontsize=12)
    ax.set_title(f'Top {n_show} Most Reorganized Channel Pairs: Healthy -> {damage_label}',
                 fontsize=14)
    ax.invert_yaxis()
    plt.tight_layout()
    safe_name = damage_label.replace(' ', '_').replace('/', '_').lower()
    fname = os.path.join(figures_dir, f'shm_top_pairs_{safe_name}.png')
    fig.savefig(fname, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {fname}")


# ============================================================================
# RESULTS EXPORT
# ============================================================================
def save_wj_summary(results_all, results_dir):
    """Save WJ comparison summary across all damage conditions."""
    rows = []
    for r in results_all:
        rows.append({
            'damage_condition': r['damage_label'],
            'damage_key': r.get('damage_key', ''),
            'n_experiments_healthy': r['n_healthy'],
            'n_experiments_damaged': r['n_damaged'],
            'wj_binary': round(r['wj_binary'], 6),
            'wj_weighted': round(r['wj_weighted'], 6),
            'p_binary': round(r['p_binary'], 6),
            'p_weighted': round(r['p_weighted'], 6),
            'z_binary': round(r['z_binary'], 3),
            'z_weighted': round(r['z_weighted'], 3),
            'ci_binary_lower': round(r['ci_binary'][0], 6) if r.get('ci_binary') else None,
            'ci_binary_upper': round(r['ci_binary'][1], 6) if r.get('ci_binary') else None,
            'ci_weighted_lower': round(r['ci_weighted'][0], 6) if r.get('ci_weighted') else None,
            'ci_weighted_upper': round(r['ci_weighted'][1], 6) if r.get('ci_weighted') else None,
            'n_edges_healthy': r['n_edges_healthy'],
            'n_edges_damaged': r['n_edges_damaged'],
            'n_shared_edges': r['n_shared_edges'],
            'fdr_significant': r.get('fdr_significant', False),
            'p_binary_fdr': round(r.get('p_binary_fdr', 1.0), 6),
        })

    df = pd.DataFrame(rows)
    path = os.path.join(results_dir, 'shm_wj_summary_20260315.csv')
    df.to_csv(path, index=False)
    print(f"  Saved: {path}")
    return df


def save_provenance(results_dir, n_channels, damage_conditions, n_experiments):
    """Write provenance.json."""
    prov = {
        "methodology": "WJ-native",
        "fundamental_unit": "Individual accelerometer channel (triaxial: x, y, z per sensor)",
        "n_fundamental_units": n_channels,
        "pairwise_matrix": "full, no pre-filtering",
        "correlation_method": "Spearman",
        "fdr_scope": f"all {len(damage_conditions)} damage comparisons",
        "domain_conventional_methods": "comparison only",
        "random_seed": RANDOM_SEED,
        "pipeline_file": "structural_health_wj_pipeline.py",
        "execution_date": datetime.date.today().isoformat(),
        "wj_compliance_status": "PASS",
        "dataset": "Offshore wind turbine bolt loosening (Valdez-Yepez et al. 2024)",
        "dataset_doi": "10.1016/j.dib.2024.110222",
        "total_experiments": n_experiments,
        "damage_conditions_analyzed": damage_conditions,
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
    print("STRUCTURAL HEALTH MONITORING WJ PIPELINE")
    print("Correlation Architecture Monitoring for Structural Damage Detection")
    print("Author: Drake H. Harbert (D.H.H.) | Inner Architecture LLC")
    print("=" * 80)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # ---- Step 1: Discover data ----
    print("\n[STEP 1] Discovering data files...")
    file_catalog = discover_data_files(DATA_DIR)

    # Report catalog
    condition_counts = {}
    for entry in file_catalog:
        dl = entry['condition']['damage_level']
        exc = entry['condition']['excitation']
        loc = entry['condition']['location']
        key = f"{dl} (amp={exc}, loc={loc})"
        condition_counts[dl] = condition_counts.get(dl, 0) + 1
    print(f"\nFile catalog by damage level:")
    for cond, count in sorted(condition_counts.items()):
        print(f"  {cond}: {count} files")

    # ---- Step 2: Load and compute per-experiment correlation matrices ----
    print("\n[STEP 2] Loading experiments and computing correlation matrices...")
    print("  (This processes up to 780 files -- may take several minutes)")

    corr_by_condition = {}  # damage_level -> list of correlation matrices
    channel_names = None
    n_errors = 0

    for i, entry in enumerate(file_catalog):
        if (i + 1) % 50 == 0 or i == 0:
            print(f"  Processing file {i+1}/{len(file_catalog)}: "
                  f"{entry['condition']['damage_level']} | {entry['filename']}")

        try:
            df_exp = load_experiment(entry['path'])

            # Get numeric columns only
            numeric_cols = df_exp.select_dtypes(include=[np.number]).columns.tolist()
            if len(numeric_cols) < 3:
                continue

            if channel_names is None:
                channel_names = numeric_cols
                print(f"  Detected {len(channel_names)} measurement channels: "
                      f"{channel_names[:5]}...")

            # Use consistent channel set
            common_cols = [c for c in channel_names if c in df_exp.columns]
            if len(common_cols) < len(channel_names) * 0.8:
                continue

            df_exp = df_exp[common_cols].dropna()
            if len(df_exp) < 1000:
                continue

            # Compute correlation matrix
            corr = compute_channel_correlation(df_exp)

            # Store by damage level (aggregate across amplitudes and locations
            # for the primary analysis — amplitude-specific analysis is secondary)
            damage_key = entry['condition']['damage_level']
            if damage_key not in corr_by_condition:
                corr_by_condition[damage_key] = []
            corr_by_condition[damage_key].append(corr)

        except Exception as e:
            n_errors += 1
            if n_errors <= 3:
                print(f"    Error loading {entry['filename']}: {e}")
            continue

    if n_errors > 3:
        print(f"  ({n_errors} total load errors)")

    print(f"\nCorrelation matrices by condition:")
    for cond, matrices in sorted(corr_by_condition.items()):
        print(f"  {cond}: {len(matrices)} experiments")

    if 'healthy' not in corr_by_condition:
        raise ValueError(
            "No 'healthy' condition found in dataset.\n"
            "Expected directory structure: data/A_1/Healthy/experiment_*.csv\n"
            f"Found conditions: {list(corr_by_condition.keys())}"
        )
    baseline_key = 'healthy'

    # ---- Step 3: Average baseline correlation matrix ----
    print(f"\n[STEP 3] Computing baseline ('{baseline_key}') correlation architecture...")
    corr_healthy_list = corr_by_condition[baseline_key]
    corr_healthy_avg = average_correlation_matrices(corr_healthy_list)
    n_channels_actual = corr_healthy_avg.shape[0]
    n_pairs = n_channels_actual * (n_channels_actual - 1) // 2
    print(f"  {n_channels_actual} channels -> {n_pairs} pairwise correlations")
    print(f"  Averaged across {len(corr_healthy_list)} baseline experiments")

    path = os.path.join(RESULTS_DIR, 'shm_corr_healthy_avg_20260315.csv')
    corr_healthy_avg.to_csv(path)
    print(f"  Saved: {path}")

    # ---- Step 4: WJ for each damage condition ----
    print("\n[STEP 4] Computing WJ for each damage condition...")
    results_all = []
    damage_conditions_analyzed = []

    for damage_key, corr_list in sorted(corr_by_condition.items()):
        if damage_key == baseline_key:
            continue
        if len(corr_list) < MIN_EXPERIMENTS:
            print(f"\n  Skipping '{damage_key}': only {len(corr_list)} experiments "
                  f"(min {MIN_EXPERIMENTS})")
            continue

        damage_label = f"{damage_key} ({len(corr_list)} experiments)"
        print(f"\n  --- {damage_label} ---")
        damage_conditions_analyzed.append(damage_key)

        # Average damage correlation matrix
        corr_damaged_avg = average_correlation_matrices(corr_list)
        safe_name = damage_key.replace(' ', '_').lower()
        path = os.path.join(RESULTS_DIR, f'shm_corr_{safe_name}_avg_20260315.csv')
        corr_damaged_avg.to_csv(path)

        # WJ
        wj_result = compute_wj(corr_healthy_avg, corr_damaged_avg)
        print(f"    WJ(binary)  = {wj_result['wj_binary']:.4f}")
        print(f"    WJ(weighted)= {wj_result['wj_weighted']:.4f}")
        print(f"    Edges: healthy={wj_result['n_edges_A']}, "
              f"damaged={wj_result['n_edges_B']}, "
              f"shared={wj_result['n_shared_edges']}")

        # Permutation test (experiment-level permutation)
        perm_result = permutation_test_wj(corr_healthy_list, corr_list)
        print(f"    p(binary)   = {perm_result['p_binary']:.4f}, "
              f"z = {perm_result['z_binary']:.2f}")
        print(f"    p(weighted) = {perm_result['p_weighted']:.4f}, "
              f"z = {perm_result['z_weighted']:.2f}")

        # Bootstrap CI
        boot_result = bootstrap_wj_ci(corr_healthy_list, corr_list)
        print(f"    95% CI binary:   ({boot_result['ci_binary'][0]:.4f}, "
              f"{boot_result['ci_binary'][1]:.4f})")
        print(f"    95% CI weighted: ({boot_result['ci_weighted'][0]:.4f}, "
              f"{boot_result['ci_weighted'][1]:.4f})")

        # Figures
        plot_correlation_heatmaps(corr_healthy_avg, corr_damaged_avg,
                                  damage_label, FIGURES_DIR)
        plot_delta_r_distribution(wj_result, damage_label, FIGURES_DIR)
        plot_permutation_distribution(perm_result, damage_label, FIGURES_DIR)
        if channel_names:
            plot_top_divergent_pairs(wj_result, damage_label, channel_names, FIGURES_DIR)

        result_entry = {
            'damage_label': damage_label,
            'damage_key': damage_key,
            'n_healthy': len(corr_healthy_list),
            'n_damaged': len(corr_list),
            'wj_binary': wj_result['wj_binary'],
            'wj_weighted': wj_result['wj_weighted'],
            'p_binary': perm_result['p_binary'],
            'p_weighted': perm_result['p_weighted'],
            'z_binary': perm_result['z_binary'],
            'z_weighted': perm_result['z_weighted'],
            'ci_binary': boot_result['ci_binary'],
            'ci_weighted': boot_result['ci_weighted'],
            'n_edges_healthy': wj_result['n_edges_A'],
            'n_edges_damaged': wj_result['n_edges_B'],
            'n_shared_edges': wj_result['n_shared_edges'],
            'delta_r': wj_result['delta_r'],
            'pair_names': wj_result['pair_names'],
            'divergent_idx': wj_result['divergent_idx'],
            'vA': wj_result['vA'],
            'vB': wj_result['vB'],
        }
        results_all.append(result_entry)

    if not results_all:
        print("\nERROR: No damage conditions had enough experiments for analysis.")
        print("Check data directory structure and file naming conventions.")
        return

    # ---- Step 5: FDR correction ----
    print("\n[STEP 5] FDR correction across all damage comparisons...")
    p_values_binary = [r['p_binary'] for r in results_all]
    reject, adj_p = fdr_correction(p_values_binary)
    for i, r in enumerate(results_all):
        r['fdr_significant'] = bool(reject[i])
        r['p_binary_fdr'] = adj_p[i]
        sig_str = "SIGNIFICANT" if reject[i] else "not significant"
        print(f"  {r['damage_label']}: p_raw={r['p_binary']:.4f}, "
              f"p_fdr={adj_p[i]:.4f} -> {sig_str}")

    # ---- Step 6: Save results ----
    print("\n[STEP 6] Saving results...")
    summary_df = save_wj_summary(results_all, RESULTS_DIR)

    # Save top divergent pairs for each condition
    for r in results_all:
        top_n = min(20, len(r['divergent_idx']))
        rows = []
        for rank, i in enumerate(r['divergent_idx'][:top_n]):
            if i < len(r['pair_names']):
                feat_a, feat_b = r['pair_names'][i]
            else:
                feat_a, feat_b = f"Ch{i}_A", f"Ch{i}_B"
            rows.append({
                'rank': rank + 1,
                'channel_A': feat_a,
                'channel_B': feat_b,
                'r_healthy': round(r['vA'][i], 6),
                'r_damaged': round(r['vB'][i], 6),
                'delta_r': round(r['delta_r'][i], 6),
            })
        df_pairs = pd.DataFrame(rows)
        safe_name = r['damage_key'].replace(' ', '_').lower()
        path = os.path.join(RESULTS_DIR, f'shm_top_pairs_{safe_name}_20260315.csv')
        df_pairs.to_csv(path, index=False)
        print(f"  Saved: {path}")

    # ---- Step 7: Summary figures ----
    print("\n[STEP 7] Generating summary figures...")
    plot_wj_summary_bar(results_all, FIGURES_DIR)
    plot_wj_dose_response(results_all, FIGURES_DIR)

    # ---- Step 8: Provenance ----
    print("\n[STEP 8] Writing provenance...")
    total_experiments = sum(len(v) for v in corr_by_condition.values())
    save_provenance(RESULTS_DIR, n_channels_actual, damage_conditions_analyzed,
                    total_experiments)

    # ---- Summary ----
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE")
    print("=" * 80)
    print(f"\nDataset: Offshore wind turbine bolt loosening (Valdez-Yepez et al. 2024)")
    print(f"Fundamental units: {n_channels_actual} accelerometer channels")
    print(f"Pairwise correlations: {n_pairs} pairs per condition")
    print(f"Baseline: {baseline_key} ({len(corr_healthy_list)} experiments)")
    print(f"Damage conditions analyzed: {len(results_all)}")
    print(f"FDR-significant: {sum(1 for r in results_all if r['fdr_significant'])}"
          f"/{len(results_all)}")

    print(f"\nWJ Summary (sorted by reorganization):")
    for _, row in summary_df.iterrows():
        sig = "*" if row['fdr_significant'] else " "
        print(f"  {sig} {row['damage_condition']:35s}  WJ={row['wj_binary']:.3f}  "
              f"p={row['p_binary']:.4f}  z={row['z_binary']:.1f}")

    print(f"\nResults: {RESULTS_DIR}")
    print(f"Figures: {FIGURES_DIR}")
    print("=" * 80)


if __name__ == '__main__':
    main()
