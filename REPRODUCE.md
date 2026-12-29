# Reproduction guide

## Offline checks

Use Python 3.11 or 3.12 on Linux. From the repository root, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/verify_paper_tables.py
python -m pytest -q tests/
sha256sum --strict -c SHA256SUMS.txt
```

After dependencies are installed the unit suite needs no network, accelerator, upstream repository or training cache. It tests the released split manifests, replays archived stream and prediction ledgers, and checks periodic graph invariance, derivatives and checkpoint transfer on generated CPU fixtures. The synthetic atom types and force-field coefficients used by the rotation test have no scientific interpretation. The test compares an independently refitted set of isotherm coefficients within numerical tolerances and also checks exact replay of the stored coefficients.

## ID manifests

- `splits/splits.csv.xz` records structure ID, group, fold, role, table membership and raw CIF hashes. A vertical bar separates multiple hashes.
- `splits/locked_blind_families.json` and `splits/blind_ids.csv` give the reserved 277 structures in 236 groups. Labels were available for only 29 structures in the scored tasks.
- `splits/cohort.json.xz`, `splits/folds.json` and `splits/matched_4b.json` specify development populations, grouped folds and the matched hMOF subset. Use the independent training list for hMOF evaluation. The full list includes historical structures.
- `splits/nested_splits.csv.xz` records sample-size subsets. `splits/cross_family_folds.csv.xz` records non-MOF transfer splits. The remaining ID lists allow the tests to reconstruct the folds without reading targets.

## Scope of the archive

The release includes numerical summaries and selected solver inputs and outputs for offline checks. The original study used Skarstrom 0.26.1. Upstream data and reference inputs retain their respective licenses. See [DATA_LICENSES.md](DATA_LICENSES.md).

Training and full replay require separate upstream structures and labels, SpbNet code and assets (including the UFF file), processed graph caches, model weights and job-specific environment variables. Scripts named `check_*.py` are additional integration checks for those runs. All numerical figure inputs resolve to data_summary. The scripts write to reproduced/ and local fonts can change appearance. Style and export functions use standard Matplotlib. The offline tests do not refit the full study, regenerate the figures or rerun the single-pass blind experiment.

## CPU inference and weights

For the release bundle, place both distribution files in the same working directory and verify them before loading.

```bash
sha256sum -c ThermoPore-Process-v1.1-weights.tar.gz.sha256
tar -xzf ThermoPore-Process-v1.1-weights.tar.gz
(cd weights && sha256sum -c SHA256SUMS)
python src/predict_cif.py examples/hMOF-3001056.cif --weights weights/unified_97862/best.pt --geometry examples/hMOF-3001056.geometry.json --output prediction.json
python src/predict_cif.py examples/hMOF-3001056.cif --weights ThermoPore-Process-v1.1-weights.tar.gz --size 4996 --pressure 0 0.01 0.1 0.9 2.5 --format csv
THERMOPORE_WEIGHTS="$PWD/ThermoPore-Process-v1.1-weights.tar.gz" python -m pytest -q tests/
```

Use trusted weights. The v1.1 archive has 37 checkpoints (SHA-256 4c9c83fad0906919d404f439836c022b0155b95c6f324c3e92aa2a5c1d7da7ab). These include two pure models, 30 CoRE heads (two tasks, five folds, seeds 1/7/19), three separate Xe/Kr networks and two size-matched H2 heads. Use the archive or extracted weights directory for all tasks. A single .pt supports pure CO2/N2. Set THERMOPORE_WEIGHTS as above to enable all archive-dependent tests. The earlier v1.0 archive supports only the original three tasks and seed 1.

The example is hMOF-3001056 from the development evaluation split. Its CIF and five geometric descriptors originate from MOFdb. Its reference predictions come from the archived development outputs. The optional geometry JSON must match the CIF SHA-256 and supply pld and lcd in angstrom, void_fraction, surface_area_m2g and surface_area_m2cm3. No uptake or heat labels are needed. For a new ordered periodic structure, omit --geometry. Zeo++ then estimates pore diameters, a geometric point-probe void fraction (100,000 trials), and accessible area with a 1.86 angstrom probe (2,000 trials per atom). These definitions can differ from MOFdb and change predictions. For a failed tessellation only, the geometry worker retries on two coordinate copies with deterministic perturbations of 0.00001 and 0.00002 angstrom. PLD and LCD must agree within 0.01 angstrom. JSON flags this fallback. Graph and insertion coordinates stay unchanged. Unstable tessellations require verified descriptors. Partial occupancies and elements outside the 74-element numeric dispersion table are rejected. The table was recovered from the archived structural inputs. CPU insertion uses 8,192 scrambled Sobol positions and six radial probes.

The default temperature is 298 K. Output contains capacities (mol/kg), reference affinities (1/bar), site heats (kJ/mol), requested uptake and positive Qst. For any requested pressure P, each site contributes a b P/(1+b P). At temperature T the affinity is b_ref exp[(h/R)(1/T - 1/298)]. Qst averages site heats with weights a b/(1+b P)^2. Predictions outside the original pressure and temperature coverage are extrapolations. The 14 checks use CO2 at 0.01, 0.05, 0.1, 0.5 and 2.5 bar and N2 at 0.09 and 0.9 bar with the original descriptors. CPU floating point and triangulation can introduce small differences.

## Development process exports

- `data_summary/downstream_cbm_unified/` covers the same 40 materials, 37 families and five folds. Use panel40, common, double90. The label pore means Geo. A positive gain in paired.csv equals baseline MAE minus Unified MAE. The delta_spb fields in metrics.csv use the reverse sign. Selection regret is conditional on a feasible proposal. The top-three list may have fewer than three eligible crystals.
- `data_summary/winner_characterization/` contains the eight structures, kinetic scans at both optima, equilibrium comparisons and locked 198/142 coal replay statistics. See metadata.json for definitions, missing fields and the XILLEL numerical sensitivity check.
- The four standalone heat and methane tables are direct copies of the development ledgers. The compressed ranking table is readable directly by pandas.

## Transfer replay

Use the verified archive from the repository root.

```bash
python src/predict_cif.py examples/YIWNIB_clean.cif --weights ThermoPore-Process-v1.1-weights.tar.gz --task all --pressure 0 0.1 1 10
python src/predict_cif.py examples/YIWNIB_clean.cif --weights weights --task c3 --format csv
```

The reference file records out-of-fold predictions for YIWNIB_clean. The first array is CH4 then N2 at 0.1, 1 and 10 bar total pressure for an equimolar mixture. The second array is S_inf, K8, K6. Henry coefficients use mol/kg/Pa and S_inf = K8/K6. No Henry coefficients are input. Neither a finite-pressure C3 mixture nor a fixed-bed simulation is inferred by the transfer heads.

Automatic fold selection matches exact development CIF bytes using SHA-256 and never selects an in-sample fold for a matching task. Reformatted files, aliases and unseen families cannot be distinguished by that check. For unrecognized CIFs, the default uses all five folds. Within a fold the seed ensemble averages loadings arithmetically and Henry coefficients geometrically. Fold estimates are averaged arithmetically before taking the ratio. Use --fold 0 through --fold 4 for a single head. A one-head standard deviation of zero carries no uncertainty information. Only ordered periodic structures with supported elements and valid pore geometry are in scope. CoRE uses 32,768 radial and 131,072 orientational C3 samples with the same five zero placeholders as in transfer training. Pure, Xe/Kr and H2 branches consume geometry metadata. CoRE always uses the 97,862 encoder. With v1.1, --seeds auto uses all available seeds on CoRE and Xe/Kr. Use --seeds 1 to restrict those tasks to seed 1.

## Numerical scope

The verifier compares independently specified printed values to archived measurements, processed predictions and summary statistics. It recomputes target-wise macro errors, grouped isolation, fixed-bed joins, classification, curve counts, Pareto points, reversals and material properties. The fixed-bed work and cost optima are separate. Archived interpolation statistics, bootstrap decisions, some violation counts and the full-budget tree scores are checked at summary level. No new blind predictions, bootstrap fitting, molecular simulation, training or process optimization occur. Verification fails on a mismatched printed value. The checksum command also detects changes that do not affect rounded numbers.

Python lzma and pandas read .xz files directly. To inspect an uncompressed copy, use xz -dc splits/splits.csv.xz. Test fixtures are unpacked in a temporary directory. data_summary/replay contains column projections of the source ledgers. Scored adsorption errors omit structure IDs and raw labels. Scored process rows use anonymous paired keys. Figure inputs are tested for readability without creating figures. The ordered SI script names follow the output filenames.

## Development extensions in v1.1

```bash
python src/predict_cif.py examples/hMOF-3001056.cif --geometry examples/hMOF-3001056.geometry.json --weights weights --task h2 --pressure 0 2 100
python src/predict_cif.py examples/hMOF-3001056.cif --geometry examples/hMOF-3001056.geometry.json --weights weights --task xekr --pressure 1 5 10
```

H2 uses a frozen size-matched encoder plus 171 descriptors and a six-site head. Only 2 and 100 bar at 77 K supervise this curve. Delivery in g/L is the endpoint difference and retention is the low/high ratio. Xe/Kr is a separate mixture predictor at 273 K, 20/80, assessed at 1, 5 and 10 bar. The all-task command applies one pressure list to every branch. Values outside each training range are extrapolations.

The offline verifier reads the following data_summary exports. Large CSVs use XZ compression.

- spbnet_repaired retains the 198 paired development records per method, including one six-site solver purity just over 100%. Use strict_valid for 197 physically valid pairs and raw_clean for the original 142 clean curves. Projection leaves predicted heats unchanged. The two-site solver fit has a separate convergence flag. Differences after projection cannot identify a causal encoder contribution.
- tea_breakeven reselects the cheapest feasible archived 80-cell cycle at each scenario price. Prices are hypothetical. Positive savings favor hMOF-5032952.
- bed_engineering_ledger records the actual schedules and dynamic inlet LDF coefficients. cbm_heat_sensitivity retains all 12 runs including one recovery above 100%.
- cryo_h2_transfer includes the 200 evaluation predictions per method and a sensitivity subset of 196 with physically ordered reference endpoints. The descriptor-only control is included. These development checks do not extend the blind benchmark.
