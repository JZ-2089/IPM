# Corrected domain-monitoring and design-stress results

This report contains new, harmonized experiments. It preserves the canonical manuscript and all imported results.

## Protocol

The local-support analysis uses the harmonized 20-output independent scalar isotropic Matérn-5/2 GP bank, with seeds 42, 43 and 44 defining three five-fold partitions. Each GP uses the deterministic initialization plus three optimizer restarts. Input standardization, nearest-neighbour thresholds and output-SD normalization use the corresponding training fold only. The 1,221 repeat-case records are repeated evaluations of 407 simulations, not 1,221 independent subjects.

Support thresholds are the 80th and 95th percentiles of the training self-excluded nearest-neighbour distances. The saved case-level status is an empirical simulation-design diagnostic. Error and interval width are divided by their own training-fold output SD before aggregation. Correlations are descriptive by repeat and by fold; no pooled repeated-case p-values are reported.

## Local-support results

| Seed | Status | Cases | Mean normalized absolute error | Mean dimensionless 95% width | Mean output coverage |
|---:|---|---:|---:|---:|---:|
| 42 | supported | 314 | 0.2585 | 1.2829 | 94.32% |
| 42 | near-boundary | 66 | 0.2618 | 1.4132 | 95.45% |
| 42 | outside-local-support | 27 | 0.2696 | 1.5433 | 95.56% |
| 43 | supported | 327 | 0.2597 | 1.2875 | 94.36% |
| 43 | near-boundary | 60 | 0.2595 | 1.4235 | 96.17% |
| 43 | outside-local-support | 20 | 0.2749 | 1.5598 | 95.75% |
| 44 | supported | 333 | 0.2597 | 1.2868 | 94.47% |
| 44 | near-boundary | 50 | 0.2591 | 1.4217 | 95.70% |
| 44 | outside-local-support | 24 | 0.2821 | 1.5551 | 95.42% |

The distance–mean normalized absolute-error correlations across the three partitions were 0.1193, 0.1099, 0.1436. The distance–mean dimensionless interval-width correlations were 0.7508, 0.7311, 0.7125.

Ranges/error bars in the figure span the three partition summaries. They are not independent-case confidence intervals and do not establish that a governance action improves an outcome.

## Empirical-design stress test

The random seed 42 split and radial-design split each use exactly 325 training and 82 test cases. The radial score is computed from input coordinates only, using empirical full-design min–max coordinates. It is a design-based stress test, not a physiological validity boundary or clinical OOD benchmark. The two test cohorts share 16 cases.

A common dimensionless reference uses population output SDs from the 259 rows belonging to both training sets. Thus no output from either test cohort determines that common reference. Each GP still uses its own 325 training cases for fitting.

| Scenario | Mean R² | Mean coverage | Mean normalized RMSE | Mean dimensionless 95% width |
|---|---:|---:|---:|---:|
| Random seed 42 | 0.8741 | 94.21% | 0.3476 | 1.3574 |
| Radial design | 0.8595 | 93.96% | 0.3838 | 1.4877 |

Relative increases were 10.42% in mean normalized RMSE and 9.61% in mean dimensionless interval width. For EDV alone, physical interval widths were 15.7947 and 17.7028 mL (12.08% increase).

This corrects the earlier mixed-unit averaging issue. Physical intervals remain available separately for every output; pressure, volume and pressure-derivative widths are not averaged in physical units.

## Verification and limits

Independent verification reconstructs all 40 stress posteriors from saved hyperparameters with the optimizer disabled, recomputes every metric, and checks all 15 folds of distance/threshold/normalization records. Synthetic unit-rescaling tests verify invariant standardized distances and dimensionless metrics. A further EDV GP refit after multiplying its targets by 1,000 verifies the normalization-and-fit path. All checks passed.

The stress test compares one random cohort with one radial cohort; their populations and training sets differ. It does not estimate a causal effect of distance or evaluate a deployed decision policy. The GP bank has independent scalar outputs and no trained cross-output covariance. The nearest-neighbour score may track uncertainty without identifying every high-error case. Additional anatomies and clinical data are outside this experiment.

Commands and exit codes: command_exits.jsonl. Fitted stress kernels and convergence messages: stress_gp_kernels.csv and stress_warnings.csv. GP OOF fit-level diagnostics are retained in the sibling extval/gp directory. Exact provenance and verification tolerances: environment.json, oof_settings.json, stress_settings.json and verification.json.
