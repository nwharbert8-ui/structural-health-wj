# Structural Health Monitoring via Weighted Jaccard (WJ) Analysis

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.[ZENODO_DOI].svg)](https://doi.org/10.5281/zenodo.[ZENODO_DOI])

**Author:** Drake H. Harbert (D.H.H.)
**Affiliation:** Inner Architecture LLC, Canton, OH
**ORCID:** 0009-0007-7740-3616

## Overview

This repository contains the Weighted Jaccard (WJ) correlation architecture analysis for structural health monitoring across two independent datasets:
1. **Offshore Wind Turbine** (1:20 scale model, bolt loosening damage)
2. **Hawk T1A Aircraft** (full-scale structure, panel removal damage)

The WJ methodology quantifies correlation architecture reorganization between sensor channels to detect structural damage before conventional threshold-based monitoring systems trigger alarms.

## Datasets

### 1. Offshore Wind Turbine Dataset
- **Source:** Valdez-Yepez et al. (2024), "Structural health monitoring of jacket-type support structures in offshore wind turbines: A comprehensive dataset for bolt loosening detection through vibrational analysis", *Data in Brief*
- **DOI:** [10.1016/j.dib.2024.110222](https://doi.org/10.1016/j.dib.2024.110222)
- **Structure:** 1:20 scale offshore wind turbine jacket foundation
- **Sensors:** 8 PCB Piezotronic 356A17 triaxial accelerometers (24 channels total)
- **Damage:** Bolt torque reduction from 12 Nm (healthy) to 9 Nm, 6 Nm, 0 Nm (removed)
- **Experiments:** 389 valid experiments across 4 structural levels and 3 excitation amplitudes

### 2. Hawk T1A Aircraft Dataset
- **Source:** Sherrington et al. (2024), "A full structure dataset for the Hawk T1A aircraft for structural dynamics research", University of Sheffield ORDA
- **DOI:** [10.15131/shef.data.24948549](https://doi.org/10.15131/shef.data.24948549)
- **Structure:** Full-scale BAE Systems Hawk T1A aircraft
- **Sensors:** 91 accelerometers + 40 strain gauges (131 response channels)
- **Damage:** Actual skin panel removal (5 panel locations) vs pseudo-damage (added mass)
- **Conditions:** Healthy baseline, panel removed (real damage), mass added (control)

## Key Findings

### Wind Turbine Results
- **Monotonic dose-response:** As bolt torque decreases (damage increases), WJ decreases monotonically
  - 6 Nm: WJ = 0.310 (p < 0.001, FDR-corrected)
  - 9 Nm: WJ = 0.381 (p < 0.001, FDR-corrected)
  - No bolt: WJ = 0.413 (p < 0.001, FDR-corrected)
- **Early detection:** WJ detects 6 Nm damage with 69% architecture preservation vs healthy baseline

### Hawk T1A Results
- **Discrimination capability:** Real damage vs pseudo-damage show distinct WJ signatures
  - Panel removal: ~38% correlation architecture reorganization
  - Mass addition: ~11% reorganization (3.5-fold difference)
- **Largest sensor network:** 131 channels, 8,515 sensor pairs analyzed
- **Real structural damage:** Only dataset with actual damage on full-scale structure

### Threshold Sensitivity
- **Robustness:** Monotonic ordering maintained at correlation thresholds |r| > 0.3 and |r| > 0.4
- **No parameter tuning:** Same methodology across both structures without structure-specific optimization

## Methodology

The WJ approach follows these steps:

1. **Fundamental Unit:** Individual sensor channels (accelerometer/strain gauge measurements)
2. **Pairwise Matrix:** Full correlation matrix between all sensor pairs per structural condition
3. **Architecture Comparison:** Weighted Jaccard coefficient quantifies similarity between correlation architectures
4. **Statistical Testing:** Permutation testing (n=1000) with FDR correction across all comparisons

**Key Principle:** Adapt the structure to the methodology, not the methodology to the structure. No structure-specific parameter tuning required.

## Dependencies

```
scipy
numpy
pandas
matplotlib
seaborn
h5py  # For Hawk T1A HDF5 files only
```

Install via:
```bash
pip install -r requirements.txt
```

## Usage

### Wind Turbine Analysis
```bash
python structural_health_wj_pipeline.py
```
**Note:** Requires download of wind turbine dataset from Mendeley Data (DOI: 10.17632/7qxhyjjpzf.1) and placement in `data/` directory.

### Hawk T1A Analysis
```bash
python hawk_t1a_wj_pipeline.py
```
**Note:** Requires Hawk T1A dataset files in `hawk_data/` directory.

### Threshold Sensitivity Analysis
```bash
python threshold_sensitivity.py
```
**Note:** Requires pre-computed correlation matrices from both primary pipelines.

## Output Files

### Wind Turbine Outputs
- `results/shm_wj_results_*.csv` - WJ coefficients for each damage level
- `results/shm_corr_*_avg_*.csv` - Average correlation matrices per condition
- `figures/shm_wj_*.png` - Visualization plots (300 DPI)

### Hawk T1A Outputs
- `hawk_results/hawk_wj_results.csv` - WJ coefficients for panel removal vs mass addition
- `hawk_results/hawk_corr_*_avg.csv` - Average correlation matrices per condition
- `hawk_figures/hawk_wj_*.png` - Visualization plots (300 DPI)

### Sensitivity Analysis
- `results/threshold_sensitivity_*.csv` - WJ values across correlation thresholds

## Cross-Domain Context

This structural health monitoring analysis is part of a broader cross-domain WJ methodology that has been validated across:
- **Genomics:** Gene co-expression networks (GTEx, PTSD transcriptomics)
- **Industrial:** Turbofan engines (NASA C-MAPSS), truck systems (Scania APS)
- **Financial:** Stock correlation regimes, market reorganization
- **Ecological:** Water quality parameter relationships
- **Brain Connectivity:** fMRI anesthesia-induced network changes
- **Quantum Hardware:** IBM quantum processor calibration drift

The same mathematical framework detects correlation architecture reorganization across all domains without domain-specific modifications.

## WJ Compliance

This analysis is **WJ-native** and satisfies all methodology requirements:
- ✅ Fundamental units: Individual sensor channels (not pre-aggregated subsystems)
- ✅ Full pairwise matrix: All sensor-sensor correlations computed
- ✅ No pre-filtering: Complete correlation architecture captured before WJ analysis
- ✅ Domain-invariant: Same methodology as other WJ applications
- ✅ Statistical rigor: Permutation testing with FDR correction

## Reproducibility

- **Random seed:** Fixed at 42 for all stochastic operations
- **Force recompute:** All intermediate results regenerated on each run
- **Version control:** All analysis code version-controlled via Git
- **Documentation:** Complete parameter documentation in pipeline headers

## Citation

If you use this code or methodology, please cite:

```
Harbert, D.H. (2026). Structural Health Monitoring via Weighted Jaccard Analysis [Computer software].
https://github.com/nwharbert8-ui/structural-health-wj
```

## License

MIT License - see LICENSE file for details.

## Contact

Drake H. Harbert
Inner Architecture LLC
Email: Drake@innerarchitecturellc.com
ORCID: 0009-0007-7740-3616