# Corrected joint inverse experiment: completion record

The full reference run completed successfully in **1,468.832 s (24.48 min)**. The normal final-source `--stage all` cache-validation rerun also exited 0. All outputs and source changes are confined to this folder. The imported package, archived results and v5 manuscript were not changed.

## Executed analysis

- Fixed seed-7 split: 325 training rows and all 82 holdout rows, using all 45 simulator inputs.
- Eight scalar isotropic Matérn-5/2 GPs, with four optimiser starts each, and 40 fully refitted inner-fold GPs. All 48 fits completed with **zero recorded warnings**. The eight outer kernel theta vectors exactly match the common GP branch.
- Simultaneous `a,v` and `EDPshift,LV` inference under six strategies; the other 43 inputs are known synthetic truths. This is conditional simulator inference.
- Zero noise and 2%, 5%, 10%, 25% and 50% observation noise relative to training-output population SD; 64 paired eight-output noise draws per positive level. The independent case count remains 82.
- Two training-only continuous uniform priors: training range and training 1st–99th percentile. All cases remain in the denominator.
- Both 61×61 and 121×121 joint grids; 801-point known-loading baseline. Four evaluations contain **631,728 case/draw/strategy records** in total.

The covariance is `D_GP R D_GP + diag(noise_SD²)`. Correlation is estimated from centred, sample-SD-standardised fully nested training-only OOF residuals using Ledoit–Wolf shrinkage. Marginals integrate nuisance coordinates with tensor trapezoid weights. Equal-tail intervals invert integrated piecewise-linear marginal densities on unique ordered axes; modes are marginal density modes.

## Numerical stability and independent verification

Both priors pass the prespecified 61→121 aggregate and every-case/draw credible-endpoint tolerances. No 241 grid is required by the prespecified rule. These are stability findings for the recorded tolerances, not a general proof of posterior accuracy.

| Prior | Maximum change in mean a_v MAE | Maximum change in mean loading MAE | Aggregate criteria | Every endpoint criterion |
|---|---:|---:|---|---|
| Training range | 0.0000245603 | 0.0004922712 | Pass | Pass |
| Training 1st–99th percentile | 0.0000263591 | 0.0003985827 | Pass | Pass |

The independent audit recomputed all 7,704 per-draw metric rows from the 631,728 case records with **maximum absolute discrepancy 0**. Twelve zero-noise full BiV8 posteriors were rebuilt from query caches independently. Nested-fold scaler reconstruction, outer-holdout exclusion, unit invariance and covariance/noise tests all passed. The independently recomputed correlation differs by at most 4.44×10⁻¹⁶; log likelihood agrees with SciPy within 6.22×10⁻¹⁵; output-unit log-likelihood invariance differs by at most 8.22×10⁻¹⁵.

## Primary training-range, 121-grid result at 5% noise

The following are means of 82-case metrics over 64 observation-noise draws; they are not metrics over 5,248 independent cases.

| Strategy | a_v MAE | a_v coverage | a_v interval width | Loading MAE | Loading coverage | Loading interval width |
|---|---:|---:|---:|---:|---:|---:|
| EDV, known loading | 0.181962 | 0.936738 | 0.824083 | — | — | — |
| EDV, uncertain loading | 0.219694 | 0.943598 | 0.913655 | 0.594212 | 0.956745 | 2.848079 |
| LV4, independent | 0.198750 | 0.902439 | 0.761705 | 0.633044 | 0.861852 | 2.400395 |
| LV4, correlation-aware | 0.192869 | 0.943216 | 0.764147 | 0.612900 | 0.953697 | 2.792181 |
| BiV8, independent | 0.119771 | 0.886052 | 0.488347 | 0.471711 | 0.812309 | 1.618088 |
| BiV8, correlation-aware | 0.116421 | 0.924352 | 0.516846 | 0.434776 | 0.936166 | 2.116369 |

The correlated BiV8 strategy improves error and recovers much of the interval calibration lost by treating related outputs as independent. Its mean a_v coverage at this noise level is still below 95%; this experiment does not establish universal nominal calibration or clinical validity. Full noise-level/prior summaries are in the corresponding `condition_summary.csv` files. Paired case-level uncertainty calculations are handled by the parent independent review after within-case averaging over noise draws.

## Audit and provenance

Python 3.12.8; NumPy 2.5.5; SciPy 1.18.1; scikit-learn 1.9.1; pandas 3.1.1. Numerical computation uses one BLAS/OpenMP thread.

`executed_commands.jsonl` records numerical stages. `maintenance_commands.jsonl` and `console_*.log` record final adoption, convergence and independent checks. Two failed read-only lookups are explicitly transcribed with exit 1 and do not represent failed numerical stages. All final numerical/audit commands exited 0.

The initial run began before cache-fingerprint guards were added. `provenance_adoption.json` explicitly documents this one-time development migration, the absence of a launch-time source digest and the later non-numerical code changes. Adoption occurred only after successful full completion and structural input/output checks. The final reviewed source/data/config/dependency fingerprint is **eac18ab3c33010520b460abbc9f5ec7ba68661a6ff987a9b3f233679e9ac7123**. Subsequent cache reuse validates this fingerprint, fit information and actual cache file hashes and rejects stale/missing provenance.

Noise is paired within this joint experiment. The GP-propagation branch uses a different-shaped seed-11 tensor, so cross-branch paired observation-noise comparisons must not be claimed. The optional accelerated likelihood benchmark was not substituted into the recorded reference run.
