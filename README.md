# ThermoPore-Process

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![Target Journal](https://img.shields.io/badge/Target-Fuel%20(Elsevier)-2E7D32.svg)](https://www.sciencedirect.com/journal/fuel)

Official open-science code, benchmark summaries, and non-isothermal fixed-bed process interfaces for:

> **Thermodynamically Consistent Porous-Material Foundation Modeling Bridges the Material–Process Disconnect Across Energy Gas Separations**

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
├── data_summary/         # Curated verified benchmark, blind-evaluation, disconnect & process summary tables
├── figures/              # Publication figures (Fig. 1–6, Fig. S1–S4) and plotting scripts
├── REPRODUCE.md          # Step-by-step environment & reproduction instructions
├── DATA_LICENSES.md      # Upstream dataset citations and license attributions
├── requirements.txt      # Pinned scientific computing dependencies
├── SHA256SUMS.txt        # Integrity manifest for bundled benchmark summaries and figures
└── LICENSE               # MIT License
```

## Quick Verification

See [REPRODUCE.md](REPRODUCE.md) for environment setup, unit testing, and upstream dataset placement.
