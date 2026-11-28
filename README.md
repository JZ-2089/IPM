# Cardiac simulation emulation: reproducibility data and code

This public repository accompanies the cardiac-emulation manuscript revision. It contains code and recorded results for a one-anatomy simulation study: 407 paired simulations, 45 input parameters and 20 scalar pressure/volume biomarkers. It is not a clinical prediction product. The manuscript and confidential reviewer correspondence are not deposited here.

The `main` branch contains readable source code, provenance and small result tables. **The complete data/code snapshot, including all case/draw records, numerical fields, timing evidence and audit logs, is the `Cardiac_Reproducibility_v10_Data_Code.zip` asset in [release v10-data-code](https://github.com/JZ-2089/IPM/releases/tag/v10-data-code).** The public snapshot is self-contained and does not require an earlier manuscript package. A matching archival copy is preserved on Zenodo at [DOI 10.5281/zenodo.24615669](https://doi.org/10.5281/zenodo.24615669).

## Quick verification

Run the commands below from the extracted complete Release snapshot. A source-only checkout contains the code, original data and summary tables; it does not contain every file required by `--full`.

The recorded runs used Python 3.12.8 and CPU execution. `requirements-recorded.txt` retains the complete original environment; `requirements.txt` lists direct dependencies for inspection. Use the recorded environment for numerical reproduction. Dependency versions and timing records describe the execution environment and are not performance guarantees on other systems.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-recorded.txt
.venv\Scripts\python.exe scripts/prepare_repository.py
.venv\Scripts\python.exe scripts/verify_repository.py --full
```

On macOS/Linux, substitute `.venv/bin/python` for the Windows interpreter path. Verification checks SHA-256 hashes, source-table dimensions and finite values, all 15 forward folds, 82 inverse holdouts, Model 3 prediction identity, the canonical annulus design and every compressed joint/propagation case/draw record. It does not train models.

The source archive is only about 80 kB and is included with the release. If absent from a source-only checkout, `prepare_repository.py` downloads the exact upstream archive and checks its SHA-256 before extraction. The two released CSV files correspond by row order; they do not contain biological subject identifiers.

## Analyses and evidence

| Analysis | Code and recorded results |
|---|---|
| Repeated EDV forward comparison, MI screening and isotropic/ARD Matérn-5/2 kernels | `work/results/forward_review.py`; `work/results/extended_forward/` |
| Original 82-case conditional inverse study and 64 paired draws at positive noise levels | `work/results/reviewer_inverse/` |
| Equation 37 parameter-threshold exceedance | `work/results/risk_threshold/` |
| Model 3 five-fold tabular neural surrogate | `scripts/train_physics_informed_fourchamber_surrogate.py`; `work/results/model3_fivefold/` |
| Model 3 measured training-time evidence | `work/results/model3_timing/` |
| Synthetic spatial annulus, ten observation draws and three neural initialisations | `work/results/annulus_fd/` |
| Twenty independent scalar GPs and separate one-parameter posterior propagation | `work/results/extval/gp/` |
| Corrected joint passive-coefficient/loading inversion | `work/results/extval/joint/` |
| Dimensionless empirical support diagnostics | `work/results/extval/domain/` |
| Published Sobol-raster comparison | `work/results/sobol_comparison/` |

The simple RBF GP is not the manuscript model. The Four-Chamber tabular neural surrogate predicts scalar biomarkers and is not a spatial PDE PINN. Its implemented inequalities were inactive: all 8,140 paired held-out predictions from the baseline and penalised variants were identical. The annulus is a separate synthetic field experiment. Joint two-parameter recovery fixes 43 other inputs; the distinct one-parameter propagation branch fixes 44. The repository does not claim an implemented time-series/image-conditioned hybrid, clinical benefit or governance effectiveness.

The corrected joint likelihood uses `D_GP R D_GP + diag(observation_noise_SD**2)`, so independent added noise contributes only diagonal variance. Priors are learned from training rows. Equal-tail marginal intervals are calculated after nuisance-axis integration. The original inverse study instead reports its explicitly defined highest-mass envelope; these interval procedures are not pooled.

## Refit without replacing deposited evidence

First run `prepare_repository.py`. The following command prints the full experiment plan and does not train anything:

```powershell
python scripts/reproduce.py --jobs 2
```

To execute the plan, use a fresh directory below `work/results/`:

```powershell
python scripts/reproduce.py --jobs 2 --out work/results/reproduction_01 --run
```

The runner copies source/data into the new directory, preserves the deposited records, sets one numerical thread per worker and logs every executed scientific command and exit code. It runs the baseline, repeated forward/inverse/threshold, Model 3, annulus and corrected extension branches. This can take substantial CPU time. The Sobol digitisation and hardware-dependent timing benchmark are included as recorded evidence but are not run automatically by this plan.

Four large joint case/draw CSVs are stored losslessly as `.csv.gz`. The repository verifier reads them directly. Before using the original component audit scripts, expand their expected filenames:

```powershell
python scripts/prepare_repository.py --materialize-records
```

Raw GP query caches and per-case computational caches are deliberately omitted because they can be regenerated. In particular, `joint/independent_audit.py` additionally reconstructs likelihoods from query caches: run the fresh experiment plan before that cache-dependent audit. Historical passed audit reports remain included. The fresh runner generates its own caches rather than silently adopting a historical fingerprint. Fitted GP objects needed for independent propagation checks are included in the complete snapshot, with manifest hashes.

## Provenance, licences and citation

The unchanged upstream Four-Chamber archive is from [Strocchi et al. (2022), Zenodo v1](https://doi.org/10.5281/zenodo.7405335), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Dataset and source-article attribution are in `DATA_PROVENANCE.md`, `THIRD_PARTY_NOTICES.md` and `CITATION.bib`. The authors' official original study code is linked there and is not vendored. This repository is a separate analysis implementation.

Original analysis code and executable scripts are released under the MIT License. Original documentation and derived result records created for this deposit are released under CC BY 4.0. The upstream data and source-article licences remain independent. See `LICENSE`, `LICENSES/README.md`, `CODE_LICENSE_STATUS.md` and `THIRD_PARTY_NOTICES.md`.

Each distribution has its own `MANIFEST.sha256`: the main-branch manifest covers its source/small-record subset, while the Release manifest covers the complete deposited snapshot. `records/packaging_source_map.json` maps files to the two validated source bundles. `records/portability_changes.json` records local-path redactions and two default-data-directory fixes; numerical values and experiment settings were not changed. Original versions/warnings/command failures are retained rather than discarded. The historical machine-local v5 document-protection checks are excluded because draft manuscripts and the old archive tree are not part of this deposit.
