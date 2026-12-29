<img src="assets/banner_hero.svg" width="100%" alt="ThermoPore — Thermodynamically Consistent Porous-Material Foundation Model">

<p align="center"><a href="#abstract"><img src="assets/badge0.svg" alt="Paper Study"></a> <a href="https://yonganzhang.github.io/ThermoPore-Process/"><img src="assets/badge1.svg" alt="Interactive Portal"></a> <a href="#video"><img src="assets/badge2.svg" alt="Video Overview"></a><br>
<a href="https://github.com/YonganZhang/ThermoPore-Process/releases"><img src="assets/badge3.svg" alt="v1.1 Weights 37 ckpts"></a> <a href="LICENSE"><img src="assets/badge4.svg" alt="License MIT"></a> <a href="https://www.python.org/"><img src="assets/badge5.svg" alt="Python 3.12"></a></p>

<p align="center"><a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a></p>

<a id="navigation"></a>

## <img src="assets/icon0.svg" width="23" alt=""> Quick Navigation

[Quick Start](#start) · [Results & Interactive Proof](#proof) · [Popular-Science Q&A & Animated Flowcharts](#questions) · [FAQ & Troubleshooting](#faq) · [Repository Structure & Resources](#resources) · [Citation & License](#citation)

<a id="video"></a>

## <img src="assets/icon1.svg" width="23" alt=""> Video Overview

<a href="docs/assets/thermopore_overview.mp4"><img src="docs/assets/thermopore_overview_poster.png" width="100%" alt="ThermoPore overview preview — hMOF-5032952"></a>

<a id="abstract"></a>

## <img src="assets/icon2.svg" width="23" alt=""> Abstract

A crystal that takes up more gas can require more energy to regenerate. ThermoPore converts crystal structures into pressure-dependent adsorption curves and heats, then tests candidate materials in cyclic beds. Use this repository to trace a ranking reversal, compare sorbent prices or inspect a prediction one pressure at a time.

<a id="overview"></a>

## <img src="assets/icon3.svg" width="23" alt=""> Quick Overview

- **Structure** · Combine periodic atomic coordination with gas–framework interaction probes.
- **Equilibrium** · Six positive sites give nondecreasing pure-gas isotherms and derivative-based adsorption heats.
- **Process** · Compare purity, recovery and specific work under the same cycle. The process model uses a separate competitive two-site fit.

<a id="start"></a>

## <img src="assets/icon4.svg" width="23" alt=""> Quick Start

**1. Clone the repository** with Python 3.12 available.

```bash
git clone https://github.com/YonganZhang/ThermoPore-Process.git
cd ThermoPore-Process
```

**2. Replay three temperatures** with the standard library in under two seconds on the test machine. This reads saved CPU predictions.

```bash
python sandbox/demo.py
```

**3. Run a fresh CPU forward pass** with the included pure-gas checkpoint.

```bash
python -m pip install -r requirements.txt
python src/predict_cif.py examples/hMOF-3001056.cif --weights examples/unified_97862.pt --geometry examples/hMOF-3001056.geometry.json
```

The following 15 lines report temperature (K), working capacity from 2.5 to 0.1 bar (mol/kg) and heat at 0.1 bar (kJ/mol).

```python
import json
from pathlib import Path
data = json.loads(Path("docs/data/portal_data.json").read_text())
crystal = "hMOF-3001056"
runs = [r for r in data["curves"] if r["crystal_id"] == crystal]
for run in runs:
    pressure = run["pressure_bar"]
    uptake = run["q_co2"]
    assert pressure[0] == uptake[0] == 0
    assert all(x < y for x, y in zip(uptake, uptake[1:]))
    high = pressure.index(2.5)
    low = pressure.index(0.1)
    delivery = uptake[high] - uptake[low]
    heat = run["qst_co2"][low]
    print(run["T_K"], round(delivery, 4), round(heat, 2))
```

<a id="questions"></a>

## <img src="assets/icon5.svg" width="23" alt=""> Popular-Science Q&A & Animated Flowcharts

**How does a pore become a process prediction?** The atom and probe branches supply the six-site model. The bed cycles through adsorption, blowdown, evacuation and repressurization.

![Crystal to bed](assets/arch_flow.svg)

**Why can the ranking flip?** At 2.5 bar hMOF-5032952 ranks fourth in uptake but first in feasible work. hMOF-5032614 moves from third to sixth. The right side compares independent alternatives on 198 paired records. Iso and 6Site are separate corrections of the same raw baseline.

![Rank reversal and work errors](assets/disconnect_flow.svg)

<a id="proof"></a>

## <img src="assets/icon6.svg" width="23" alt=""> Results & Interactive Proof

[Open the interactive workbench](https://yonganzhang.github.io/ThermoPore-Process/#bench) · [JSON](docs/data/portal_data.json) · [curl](sandbox/curl_verification_receipt.json)

| Benchmark | Result | Scope |
|---|---:|---|
| Blind uptake error vs SpbNet | −35% to −70% | 29 labeled blind crystals; 277 / 277 zero-anomaly compliance |
| Coal VSA work MAE reduction | −86.8% (54.3 vs 409.4 kWh/t) | 198 paired non-isothermal cycles; −77.1% via six-site repair |
| Crystal-specific heat cliffs | 27 vs 38 kJ/mol | Fixed-isotherm 80-cell recovery thresholds (5032952 vs 5032614) |
| Dry coal-capture electricity | 114.1 kWh/t (−7.2% to −9.7%) | hMOF-5032952 vs Zeolite 13X / CALF-20; break-even 17–26 USD/kg vs 13X |

<details><summary>Coal VSA work MAE breakdown (kWh/t CO₂)</summary>

| Method | 198 paired | 197 strict valid | 142 monotonic clean |
|---|---:|---:|---:|
| SpbNet | 409.44 | 411.35 | 38.18 |
| SpbNet-Iso | 378.03 | 379.78 | 38.18 |
| SpbNet-6Site | 93.68 | 93.97 | 32.82 |
| TP-4.9k | 87.89 | 88.15 | 34.24 |
| TP-98k | 54.25 | 54.34 | 24.13 |

197 strict valid excludes one six-site replay slightly above 100% purity across all methods; 142 monotonic clean restricts evaluation to strictly monotonic raw SpbNet isotherms. Additional CBM PVSA (IXURID 4/4 and XILLEL 2/4 across four heat pairs) and 77 K H₂ transfer metrics are archived in `data_summary/`.

</details>

<a id="faq"></a>

## <img src="assets/icon7.svg" width="23" alt=""> FAQ & Troubleshooting

**Why does the portal say precomputed?** Static hosting serves nine recorded responses. To run live, put the verified v1.1 archive in the repository root, run the command below and open http://127.0.0.1:8765/ locally.

```bash
python sandbox/server.py --weights ThermoPore-Process-v1.1-weights.tar.gz
```

**Do higher temperatures have measured labels?** The 308 and 318 K curves extrapolate from 298 K. Use the bundled geometry sidecar for exact CIF matching. A changed file needs a fresh geometry calculation.

<a id="resources"></a>

## <img src="assets/icon8.svg" width="23" alt=""> Repository Structure & Resources

[Source](src/) · [Sandbox](sandbox/) · [Portal](docs/) · [Splits](splits/) · [Data](data_summary/) · [Tests](tests/) · [Figures](figures/) · [Reproduction guide](REPRODUCE.md) · [Checksums](SHA256SUMS.txt)

```bash
python src/verify_paper_tables.py
sha256sum -c SHA256SUMS.txt
```

<a id="citation"></a>

## <img src="assets/icon9.svg" width="23" alt=""> Citation & License

Yongan Zhang, An Gong, Youzhuang Sun, Wei Lin. *Thermodynamically consistent porous-material foundation model resolves the material–process disconnect in energy gas separations*.

Code uses the [MIT license](LICENSE). See [data attribution](DATA_LICENSES.md) for upstream terms.
