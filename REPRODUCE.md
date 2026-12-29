# Reproducibility Guide

## 1. Environment Setup
```bash
conda create -n thermopore python=3.11 -y
conda activate thermopore
pip install -r requirements.txt
```

## 2. Core Components
- **Dual-branch crystal representation & analytical multi-site thermodynamics**: `src/arch_unified.py`, `src/arch_net.py`, `src/arch_lj.cu`, `src/arch_lj.py`
- **One-dimensional non-isothermal four-step LPP fixed-bed simulation & calibration**: `src/q3bed.py`, `src/q3scenario.py`, `src/q3tea.py`
- **Crystal-family disjoint blind evaluation & cross-family transfer**: `src/blind_evaluate.py`, `src/blind_cross_fit.py`, `src/blind_process.py`
- **Publication-grade figure generation**: `figures/scripts/plot_fig2.py` through `plot_figS3_S4.py`

## 3. Unit Tests & Verification
```bash
pytest -q tests/
sha256sum -c SHA256SUMS.txt
```

## 4. Data Acquisition
Place the upstream public porous-material structure archives (see `DATA_LICENSES.md`) under `./data/track07_spbnet` before launching full-scale retraining or GPU multi-probe insertion. All verified summary tables required to inspect metrics and regenerate manuscript summary statistics are bundled in `data_summary/`.
