# ThermoPore-Process

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![Target Journal](https://img.shields.io/badge/Target-Fuel%20(Elsevier)-2E7D32.svg)](https://www.sciencedirect.com/journal/fuel)

Official open-science code, benchmark summaries, and non-isothermal fixed-bed process interfaces for:

> **Thermodynamically consistent porous-material foundation model resolves the material–process disconnect in energy gas separations**

<p align="center">
  <img src="figures/Fig1_Architecture.png" width="92%" alt="ThermoPore-Process Architecture" />
</p>

## Highlights

- **High-Accuracy, Thermodynamically Consistent Predictions**: Integrates an E(3)-equivariant periodic atomic chemistry branch with deterministic periodic multi-probe Lennard-Jones potential sampling and analytical six-site thermodynamic equations, eliminating physically inadmissible curves (0% violations) and reducing blind adsorption errors by 35%–70% across unseen crystal families (up to 83% in cross-database validation).
- **Material–Process Disconnect Mechanism**: Links hundred-thousand-crystal equilibrium screening with benchmark-calibrated 1D non-isothermal four-step light-product pressurization (LPP) cyclic fixed-bed simulations, uncovering systematic negative-correlation rank reversals and crystal-specific adsorption-heat thermal-swing cliffs.
- **Industrial Energy-Gas Process Optimization**: Identifies process-optimal adsorbents outperforming commercial zeolite 13X and CALF-20 in coal flue-gas carbon capture (7%–10% lower electricity and 11%–30% lower parametric capture cost), while preventing mis-selection across coalbed methane upgrading, cracked-gas propylene–propane refining, and 77 K cryogenic hydrogen storage.
- **Cross-Family Generalization**: Extends zero-violation analytical predictions across 20,899 non-MOF structures (COFs, PPNs, and zeolites).

## Repository Structure

```text
ThermoPore-Process/
├── src/                  # Dual-branch physics model, CUDA multi-probe kernel, fixed-bed PDE & TEA modules
├── tests/                # Automated physical-law, split-isolation, and process-balance unit tests
├── splits/               # ID, family, raw CIF hash and fold manifests, including the 277 held-out IDs
├── data_summary/         # Curated verified benchmark, blind-evaluation, disconnect & process summary tables
├── figures/              # Publication figures (Fig. 1–6, Fig. S1–S4) and plotting scripts
├── REPRODUCE.md          # Step-by-step environment & reproduction instructions
├── DATA_LICENSES.md      # Upstream dataset citations and license attributions
├── requirements.txt      # Required scientific computing dependencies
├── SHA256SUMS.txt        # Integrity manifest for bundled benchmark summaries and figures
└── LICENSE               # MIT License
```

## Quick Verification

After installing dependencies, check the published results offline from the repository root.

```bash
python src/verify_paper_tables.py
sha256sum --strict -c SHA256SUMS.txt
```

The first command checks Table 1, Tables S1a, S2a, S2b and S3, and the numerical summaries for Figures 2–6. It uses only data_summary and splits. No checkpoints or GPU are required. See [REPRODUCE.md](REPRODUCE.md) for environment setup, unit testing, and upstream dataset placement.

## Run a CIF on CPU

The example includes a development crystal and a copy of the frozen 97,862-structure checkpoint. Run from the repository root after installing the dependencies.

```bash
python src/predict_cif.py examples/hMOF-3001056.cif --weights examples/unified_97862.pt --geometry examples/hMOF-3001056.geometry.json
python src/predict_cif.py examples/YIWNIB_clean.cif --task all --weights ThermoPore-Process-v1.1-weights.tar.gz --pressure 0 0.1 1 10
python src/predict_cif.py sample.cif --weights ThermoPore-Process-v1.1-weights.tar.gz --pressure 0 0.1 1 2.5 --format csv --output predictions.csv
```

JSON includes the six site parameters for each pure gas, CO2 and N2. CIF-only mode estimates five geometry descriptors with Zeo++. Use matching MOFdb descriptors to reproduce an existing input. Read [the reproduction guide](REPRODUCE.md) for numerical limits, weight checksums and the development process tables.

The v1.1 bundle supports --task co2n2 (default), ch4n2, c3, h2, xekr or all. The 77 K H2 branch reports volumetric uptake, delivery and retention. The 273 K Xe/Kr branch uses a 20/80 feed. The other branches default to 298 K. Ensemble dispersion is descriptive. Run python src/verify_paper_tables.py for additional checks on fixed-bed repairs, pricing, heat sensitivity and cryogenic storage.
