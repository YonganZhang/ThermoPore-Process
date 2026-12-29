# Upstream Data Sources & Attribution

This repository distributes modeling source code, process-simulation interfaces, benchmark split specifications, and aggregated evaluation tables under the MIT License. All upstream crystal structures and molecular-simulation datasets remain governed by their original open-science licenses and publications:

1. **hMOF Database** — Wilmer et al., *Nature Chemistry* 4, 83–89 (2012), DOI: `10.1038/nchem.1192`.
2. **CoRE MOF 2019** — Chung et al., *Journal of Chemical & Engineering Data* 64, 5985–5998 (2019), DOI: `10.1021/acs.jced.9b00835`.
3. **SpbNet Benchmark Suite** — Zou et al., *Nature Communications* 17, 2618 (2026), DOI: `10.1038/s41467-026-69245-y`.
4. **Zeolite 13X & CALF-20 Fixed-Bed Calibration Benchmarks** — Estupiñan Perez et al., *Sep. Purif. Technol.* 224, 553–563 (2019); Nguyen et al., *Chem. Eng. J.* 452, 139550 (2023).
5. **Techno-Economic Assessment Basis** — Subraveti et al., *Sep. Purif. Technol.* 256, 117832 (2020); Turton et al., *Analysis, Synthesis, and Design of Chemical Processes* (5th ed., 2018).

The development example hMOF-3001056 and its structural descriptors come from MOFdb (hMOF collection, reference 1). Upstream terms apply to the example data.

YIWNIB_clean is a CoRE development CIF from the public benchmark (references 2 and 3). The accompanying JSON contains archived seed-1 model outputs. The compact numerical slices in data_summary/replay inherit applicable upstream terms. The code license does not grant additional rights to the source data.

The sandbox fixture hMOF-5032952 and its five geometry fields are from MOFdb record 92768 (version dc8a0295db, reference 1). The YIWNIB_clean geometry sidecar is a local Zeo++ estimate.
