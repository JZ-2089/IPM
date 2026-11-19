# Corrected joint stiffness–loading validation

This folder contains an explicitly corrected extension of the supplied joint inverse experiment. It leaves the v5 manuscript, the imported experiment package and the archived project results unchanged.

## Scope

The analysis estimates `a,v` and `EDPshift,LV` together while fixing the other 43 simulator inputs at their known synthetic values. Six paired strategies are evaluated: EDV with known loading; EDV with unknown loading; four LV outputs with independent or residual-correlation-aware errors; and eight biventricular outputs with independent or correlation-aware errors. The GP bank consists of separate scalar Matérn-5/2 emulators, not a coregionalised GP.

The fixed seed-7 split contains 325 training and 82 holdout rows, matching the current manuscript. The outer GPs and all five inner-OOF folds use training-only standardisation, target normalisation, isotropic Matérn-5/2 kernels and four optimiser starts. The eight outer kernels match the common GP-validation branch exactly. Nested OOF residual columns are centred and standardised before Ledoit–Wolf shrinkage, making the estimated correlation invariant to positive output-unit conversion.

The covariance is `D_GP R D_GP + diag(observation_noise_SD²)`. Independent added measurement noise therefore changes only diagonal entries. The same 64 independent eight-output standard-normal arrays are reused across strategies, prior choices and positive noise levels of 2%, 5%, 10%, 25% and 50% of the corresponding training-output population SD. Zero noise has one realization. Noise draws are paired within this joint experiment; they are a separate stream from the GP-propagation branch even though both use seed 11. Repeated draws do not increase the independent case count beyond 82.

## Grids, priors and summaries

Both training-range and training 1st–99th percentile uniform priors are evaluated. All 82 cases stay in the denominator, including truths outside the percentile prior. The primary joint grids are 61×61 and 121×121, with an 801-point known-loading baseline. Integration uses tensor trapezoid weights, including half weights at endpoints. The joint density is integrated over the nuisance coordinate before marginal means, marginal density modes and equal-tail intervals are calculated. Quantiles invert the integrated piecewise-linear marginal density. Joint-MAP coordinates are not substituted for marginal modes.

`prespecified_config.json` records practical convergence tolerances. Both aggregate metrics and every paired case/draw credible endpoint are compared. If those tolerances fail, a finer grid must be run and the failed coarse comparison remains part of the record. A passed tolerance is a numerical stability statement for these metrics, not a general proof of posterior accuracy.

## Execution

The default data location is `work/results/_runtime/data/fourchamber/` relative to the experiment project layout. It contains `parameters.csv` and `outputs.csv`. The source SHA-256 values are checked against the fitted/cache provenance. A different explicit folder can be supplied with `--data`.

Run the experiment with the pinned project Python environment:

```powershell
python work/results/extval/joint/corrected_joint.py --stage all
python work/results/extval/joint/independent_audit.py
```

The stages `tests`, `fit`, `predict`, `evaluate` and `convergence` are also available. For example, a conditional finer-grid check is:

```powershell
python work/results/extval/joint/corrected_joint.py --stage predict --prior training_range --grid 241
python work/results/extval/joint/corrected_joint.py --stage evaluate --prior training_range --grid 241
python work/results/extval/joint/corrected_joint.py --stage convergence --prior training_range --coarse-grid 121 --fine-grid 241
```

Completed outputs are reused only when input, configuration, code, dependencies and recorded cache hashes agree. Missing/stale provenance raises an error. To reproduce fitting from scratch, use a fresh output folder containing these source scripts in the same relative project layout; preserve the original run for comparison. `adopt_initial_run_provenance.py` documents the one-time development migration after cache checks were added during the first controlled run. Normal fresh runs generate their provenance directly and do not require that migration.

## Principal records

- `executed_commands.jsonl`, `environment.json`: numerical-stage command arguments, exits, elapsed times and versions. `maintenance_commands.jsonl` and `console_*.log` record the final provenance/convergence/independent-audit commands; `development_diagnostics.json` discloses two corrected read-only lookup failures.
- `gp_fits.csv`, `warnings.csv`, `fit_metadata.json`: all 48 fitted kernels, optimiser settings, warnings, split IDs and scaler parameters.
- `nested_oof_residuals.csv`, `residual_correlation.csv`: the training-only covariance approximation.
- `observation_noise_standard_normals.npz`: all paired noise draws.
- `queries_*.npz` and provenance sidecars: reproducible posterior-query means and SDs.
- `evaluation_*/case_draw_results.csv`: 157,932 case/draw/strategy records for each prior/grid.
- `evaluation_*/metrics_by_draw.csv`, `condition_summary.csv`: 82-case metrics and noise-draw summaries; zero-noise coverage includes exact binomial intervals.
- `evaluation_*/zero_noise_posterior_masses.npz`: full zero-noise joint masses for all 82 cases and five unknown-loading strategies, plus the known-loading baseline.
- `grid_convergence_*.csv/.json`, `grid_endpoint_comparison_*.csv`: numerical stability checks.
- `invariance_checks.json`, `independent_numerics_audit.json`, `independent_audit.json`: unit/order/covariance checks and independent recomputation of exported results.

`benchmark_likelihood.py` retains an optional algebraically equivalent acceleration for future use. It was checked against actual 121-grid queries, with maximum log-likelihood differences below 10^-10. The recorded full experiment keeps the reference likelihood implementation; the accelerated path was not substituted during that run.

These results assess a controlled simulator inference problem. They do not establish clinical calibration, patient-specific parameter identification or governance effectiveness.
