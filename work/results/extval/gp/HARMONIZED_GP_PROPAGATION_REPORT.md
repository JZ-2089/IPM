# Corrected independent GP bank and posterior propagation

The corrected experiments completed successfully. Exported records reproduce all CV, propagation, and inverse metrics exactly at CSV precision. `record_validation.json` is the machine-readable validation result. These are simulation-data results with 44 other input parameters fixed at their known test-case values; they do not establish clinical or image-conditioned performance.

## GP protocol and provenance

The model is a bank of **20 independent scalar Gaussian processes**, not a joint or coregionalized multi-output GP. Each uses all 45 inputs and a train-only StandardScaler. The kernel is Constant(1, bounds 1e-3–1e3) × isotropic Matérn-5/2(length scale 1, bounds 1e-2–1e5) + White(noise 0.01, bounds 1e-8–10). Target normalization, alpha=1e-10, initial optimization plus three restarts, and optimizer random_state=0 match the prespecified v5 full-input isotropic model.

Three repetitions of five-fold CV use seeds 42, 43, and 44, giving 300 fitted models and 24,420 OOF rows. `case_id` is the original zero-based CSV row 0–406; `repeat` is 0–2 and `fold` is 0–4. The OOF schema is `repeat,seed,fold,case_id,output,y_true,y_pred,y_std,train_y_sd`; the final column uses population SD from the training fold only. Folds, selected training/test row IDs, raw-data hashes, versions, fitted kernels, and warning text are retained.

`run_harmonized_gp.py:43` defines the model; `:180` runs CV; `:96` validates the fixed-split cache against current data, exact row IDs, training arrays, scalers, and fit initialization. `fixed_fit_provenance.json` binds the original fit source hash to the saved model-bundle hash. Source edits made after fitting changed validation, numerical interval checks, and portable logging; they did not replace the fitted GPs.

## Forward validation

The mean of the 20 output-specific mean fold R² values is **0.87415052**; corresponding 95% marginal prediction coverage is **94.6511%**. The alternative mean of output-specific pooled-OOF R² over repetitions is 0.87632986 and is labelled separately. Neither statistic pools raw output units into a single R².

For LV EDV, fold RMSE is 3.80244962 ± 0.22640021 and coverage is 95.0868%, matching the canonical full-input isotropic v5 model. Output-specific results are in `cv_output_summary.csv`, `cv_fold_metrics.csv`, and `cv_pooled_per_repeat.csv`; raw predictions are in `oof_predictions.csv`.

Five CV fits emitted captured L-BFGS `ConvergenceWarning` messages reporting abnormal termination: EDP,lv (repeat 0/fold 3), pMax,lv (repeat 1/folds 2 and 4), EDV,rv (repeat 2/fold 2), and VMax,la (repeat 1/fold 3). The complete messages and iteration counts are in `cv_warnings.csv`. The fixed-split fits emitted no warnings. These primary fits remain the prespecified four-start results.

## Conditional inverse and predictive propagation

The fixed split uses `default_rng(7).permutation(407)`: first 82 rows are test cases; remaining 325 are training cases. All 82 are retained. The primary uniform prior spans training-only 1st–99th percentiles of a_v; the sensitivity prior spans the training-only range. Three test truths fall outside the percentile prior, and none falls outside the range prior.

The likelihood incorporates GP marginal uncertainty and EDV observation noise. Noise SD is 0, 0.02, 0.05, 0.10, 0.25, or 0.50 times the training EDV SD. Each positive level has 64 paired normal-noise draws (seed 11), shared across priors and noise levels. There are 321 draws/control rows per case and prior, producing **52,644 inverse rows** and **1,052,880 case/draw/output rows**. The number of distinct test cases is 82, not the number of repeated noisy rows.

Posterior integration uses trapezoidal endpoint weights on 400 a_v points. Parameter intervals integrate and invert the piecewise-linear nodal posterior density; parameter edge modes use density after removal of endpoint quadrature weights (`run_harmonized_gp.py:253`, `:261`, `:377`). Predictive means and variances follow the law of total expectation/variance. Predictive intervals invert the Gaussian-mixture CDF directly; they are not mean ± 1.96 times a moment-matched SD (`:287`, `:344`).

The already observed EDV channel is reported separately as a Gaussian-conditioned reconstruction. At zero observation noise its mean and interval equal the observation exactly, with zero SD; it is excluded from predictive aggregates. The primary predictive summary is an unweighted mean of 19 output-specific R²/coverage scores, preserving units within each output.

| EDV observation noise / training SD | Primary macro-19 R² | Primary marginal coverage |
|---:|---:|---:|
| 0 | 0.86137109 | 94.9294% |
| 0.02 | 0.86133519 | 94.9675% |
| 0.05 | 0.86122404 | 94.9695% |
| 0.10 | 0.86090189 | 94.9113% |
| 0.25 | 0.85942471 | 94.7920% |
| 0.50 | 0.85750076 | 94.7940% |

At zero noise, the range-prior sensitivity gives macro-19 R²=0.86134565 and coverage=95.0578%. For the primary prior, a paired 2,000-resample case bootstrap gives macro-19 R² interval [0.83426031, 0.87863463] and coverage interval [93.3890%, 96.3415%]. Resampling preserves all outputs for a case; these intervals condition on the fitted models and selected split. Positive-noise 5th–95th draw percentiles describe noise variation over the same 82 cases and are not independent-case confidence intervals.

For a_v itself at zero observation noise, the percentile prior gives MAE=0.18205890, RMSE=0.22687720, interval coverage=92.6829%, mean interval width=0.79863991, and density-edge mode rate=32.9268%. The training-range sensitivity gives MAE=0.18132581, RMSE=0.22639197, coverage=93.9024%, mean width=0.81899973, and edge-mode rate=29.2683%. Noise-dependent inverse results are in `propagation_inverse_summary.csv`; case-bootstrap intervals are in `propagation_inverse_zero_noise_case_bootstrap.csv`. Edge modes and prior truncation should remain visible in interpretation.

## Numerical verification

The 800-point grid check covers all 82 cases at zero noise under both priors, plus eight prespecified cases at draws 0, 1, and 63 for every positive noise level. Retained dense records contain 8,080 output rows and 404 inverse rows. Maximum mixture-CDF residuals are 9.9998e-11 (400 points) and 9.9906e-11 (800 points), meeting the 1e-10 tolerance.

The largest predictive interval-endpoint change is **6.8493e-6 training SD**, and the largest a_v interval-endpoint change is **3.0105e-6**. The largest a_v mean change is 4.1422e-6. No output coverage, a_v coverage, or density-edge-mode decision changes. Raw maximum output differences mix units and should not be used as a scientific aggregate; output-specific dense records are retained.

Regression checks verify that perturbing held-out a_v values leaves both priors unchanged, a uniform posterior gives exact [0.025, 0.975] parameter quantiles, endpoint-peaked densities flag edge modes, and single-Gaussian/bimodal mixture quantiles match independent references. Saved-record validation also reconstructs the prescribed train-only priors, paired observations, inverse metrics, and dense-grid comparisons directly from exported records. All CV, propagation-output, and inverse metric discrepancies are zero.

## Execution and deliverables

`commands.json` contains exact model-stage commands, source hashes, times, and exits: fixed split 45.33 s / exit 0; CV 309.47 s / exit 0; propagation 270.34 s / exit 0. `additional_commands.json` retains validator and dense-export commands. An initial validator returned exit 1 because the first live propagation version had not exported the optional dense-grid CDF diagnostic file. A no-refit dense export completed in 60.56 s / exit 0; subsequent validators pass. The main pipeline source now exports those diagnostics itself. No failed scientific fit was silently retried or replaced.

Python 3.12.8; NumPy 2.5.5; pandas 3.1.1; SciPy 1.18.1; scikit-learn 1.9.1; joblib 1.6.0. Stage logs retain full output. The portable command is `python run_logged.py --jobs 2`; the wrapper limits numerical-library threads to one, preserves earlier command/log history on rerun, and has a no-fit logging smoke check. Run `validate_artifacts.py` after the pipeline to regenerate the exported-record validation and inverse case summaries.

Interpretation excludes cross-output GP error covariance, uncertainty in the other 44 inputs, clinical discrepancy, and anatomical variability. The bank is a conditional tabular emulator; it is not a spatial PDE PINN or a time-series/image-conditioned model.
