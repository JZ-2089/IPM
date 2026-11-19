# Posterior simulation-parameter exceedance

This analysis evaluates the posterior-threshold operation in Equation 37 as a simulation-parameter event. It estimates P(aᵥ > t | observed EDV, known non-target simulator inputs) for all 82 held-out Four-Chamber cases.

The primary event is aᵥ > 1.0. The fixed sensitivity thresholds are 0.8 and 1.2. The training parameter range is 0.500607–1.499780, placing 1.0 near its midpoint. These values describe the synthetic design and have no established clinical interpretation. Thresholds and probability cutoff 0.5 were fixed before scoring. The 82 held-out truths contain 61, 48 and 28 exceedances at thresholds 0.8, 1.0 and 1.2.

## Reconstruction and design

The 325/82 seed-7 training/test split, training-only scaling, retained input sets and fitted GP hyperparameters were recovered from the existing inverse metadata. The GP optimizer was disabled while reconstructing the fitted predictive distribution. The full configuration uses 45 inputs and an isotropic Matérn-5/2 kernel. The screened configuration uses eight inputs and an ARD Matérn-5/2 kernel. Both include the fitted white-noise term. The non-target inputs for each inverse case remain fixed at their known simulation values.

For a uniform discrete prior at 400 equally spaced values, a mass at each candidate aᵥ is proportional to exp[−(EDV − GP mean)²/(2V)]/√V, with V equal to GP predictive variance plus added observation variance. The posterior exceedance probability is the sum of normalized masses at grid points strictly above the threshold. The primary support uses the training minimum and maximum. The training 1st–99th percentile support (0.52314944–1.48949560) supplies a prior-support sensitivity check. Three truths outside the latter support remain in the denominator.

The noise schedules exactly reproduce the prior inverse analysis. Gaussian observation SD is 0, 2, 5, 10, 25 or 50% of training EDV SD (14.1212 mL), and 0.5, 1 or 2 times the respective emulator's mean training leave-one-out predictive SD. There is one realization at zero noise and 64 paired realizations at every positive level, using noise seed 11. The emulator-scale schedule assigns different absolute noise to the two GP configurations.

Uniform-grid-prior exceedance probability and training exceedance prevalence are constant no-observation comparators. All 82 held-out cases contribute to every condition. No probability recalibration or classifier tuning was performed on the holdout.

## Primary performance

The primary prior is the training range and the observation has zero added noise. Brackets give 95% percentile bootstrap intervals from 5,000 paired resamples of the 82 cases. These intervals condition on the fitted training models and fixed threshold.

| Predictor | Brier score | ROC-AUC | Log loss | Accuracy |
| --- | --- | --- | --- | --- |
| Full-45 isotropic | 0.159 [0.121, 0.200] | 0.838 [0.739, 0.923] | 0.490 [0.392, 0.602] | 0.744 [0.646, 0.829] |
| Screened-8 ARD | 0.221 [0.188, 0.254] | 0.684 [0.563, 0.796] | 0.625 [0.552, 0.701] | 0.634 [0.524, 0.732] |
| Uniform grid prior | 0.250 [0.250, 0.250] | 0.500 [0.500, 0.500] | 0.693 [0.693, 0.693] | 0.585 [0.476, 0.695] |
| Training prevalence | 0.244 [0.233, 0.255] | 0.500 [0.500, 0.500] | 0.681 [0.659, 0.703] | 0.585 [0.476, 0.695] |

Both fitted configurations improved on the constant baselines in Brier score and log loss. The full-minus-screened Brier difference was -0.0617 [-0.0963, -0.0253], and the ROC-AUC difference was 0.1538 [0.0507, 0.2596]. Input count and length-scale structure both vary between these configurations.

At the fixed probability cutoff 0.5, classifications were

| Configuration | TP | TN | FP | FN | Sensitivity | Specificity | Precision | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full-45 isotropic | 38 | 23 | 11 | 10 | 0.792 [0.673, 0.898] | 0.676 [0.515, 0.833] | 0.776 [0.660, 0.887] | 0.784 [0.688, 0.865] |
| Screened-8 ARD | 30 | 22 | 12 | 18 | 0.625 [0.479, 0.762] | 0.647 [0.486, 0.808] | 0.714 [0.568, 0.848] | 0.667 [0.541, 0.771] |

## Reliability

Five probability bins of width 0.2 were fixed in advance. The reported expected calibration error (ECE) is the bin-count-weighted mean absolute difference between observed event fraction and mean probability. The full and screened ECEs were 0.087 [0.048, 0.177] and 0.093 [0.060, 0.210]. These sparse bins have wide exact binomial intervals. The results do not establish calibration across an independent population.

| Configuration | Probability bin | Cases | Events | Mean prediction | Observed fraction [exact 95% interval] |
| --- | --- | --- | --- | --- | --- |
| Full-45 isotropic | 0.0–0.2 | 10 | 0 | 0.097 | 0.000 [0.000, 0.308] |
| Full-45 isotropic | 0.2–0.4 | 13 | 3 | 0.320 | 0.231 [0.050, 0.538] |
| Full-45 isotropic | 0.4–0.6 | 18 | 11 | 0.503 | 0.611 [0.357, 0.827] |
| Full-45 isotropic | 0.6–0.8 | 22 | 18 | 0.718 | 0.818 [0.597, 0.948] |
| Full-45 isotropic | 0.8–1.0 | 19 | 16 | 0.887 | 0.842 [0.604, 0.966] |
| Screened-8 ARD | 0.0–0.2 | 5 | 0 | 0.128 | 0.000 [0.000, 0.522] |
| Screened-8 ARD | 0.2–0.4 | 19 | 11 | 0.324 | 0.579 [0.335, 0.797] |
| Screened-8 ARD | 0.4–0.6 | 33 | 17 | 0.503 | 0.515 [0.335, 0.692] |
| Screened-8 ARD | 0.6–0.8 | 19 | 15 | 0.705 | 0.789 [0.544, 0.939] |
| Screened-8 ARD | 0.8–1.0 | 6 | 5 | 0.853 | 0.833 [0.359, 0.996] |

## Threshold and prior sensitivity

| Threshold | Events / 82 | Configuration | Brier | ROC-AUC | Log loss |
| --- | --- | --- | --- | --- | --- |
| 0.8 | 61 | Full-45 isotropic | 0.1276 | 0.8353 | 0.4301 |
| 1.0 | 48 | Full-45 isotropic | 0.1589 | 0.8376 | 0.4903 |
| 1.2 | 28 | Full-45 isotropic | 0.1784 | 0.7857 | 0.5165 |
| 0.8 | 61 | Screened-8 ARD | 0.1639 | 0.7198 | 0.5014 |
| 1.0 | 48 | Screened-8 ARD | 0.2206 | 0.6838 | 0.6254 |
| 1.2 | 28 | Screened-8 ARD | 0.1989 | 0.7044 | 0.5800 |

Using the percentile support at the primary threshold produced Brier scores 0.15910 and 0.21967 and ROC-AUCs 0.83762 and 0.68444. A 1,600-point zero-noise grid changed individual probabilities by at most 0.00182 across both supports and all three thresholds. On the primary support at threshold 1.0 the respective maximum changes were 0.00034 and 0.00033.

## Observation-noise sensitivity

The table uses threshold 1.0 and the training-range prior. Entries summarize the same 82 cases. Intervals below are the 5th–95th percentiles across the 64 added-noise draws. They describe noise sensitivity and have a different meaning from the case-bootstrap intervals.

| Configuration | Noise SD (% training EDV SD) | Brier [noise p05, p95] | ROC-AUC [noise p05, p95] |
| --- | --- | --- | --- |
| Full-45 isotropic | 0 | 0.1589 [0.1589, 0.1589] | 0.8376 [0.8376, 0.8376] |
| Full-45 isotropic | 2 | 0.1592 [0.1571, 0.1616] | 0.8352 [0.8297, 0.8424] |
| Full-45 isotropic | 5 | 0.1608 [0.1557, 0.1670] | 0.8326 [0.8195, 0.8430] |
| Full-45 isotropic | 10 | 0.1660 [0.1570, 0.1776] | 0.8226 [0.7949, 0.8445] |
| Full-45 isotropic | 25 | 0.1908 [0.1744, 0.2107] | 0.7709 [0.7047, 0.8283] |
| Full-45 isotropic | 50 | 0.2214 [0.2035, 0.2409] | 0.6868 [0.5988, 0.7706] |
| Screened-8 ARD | 0 | 0.2206 [0.2206, 0.2206] | 0.6838 [0.6838, 0.6838] |
| Screened-8 ARD | 2 | 0.2206 [0.2195, 0.2220] | 0.6820 [0.6765, 0.6875] |
| Screened-8 ARD | 5 | 0.2208 [0.2182, 0.2244] | 0.6821 [0.6692, 0.6942] |
| Screened-8 ARD | 10 | 0.2215 [0.2167, 0.2286] | 0.6808 [0.6591, 0.7031] |
| Screened-8 ARD | 25 | 0.2261 [0.2170, 0.2403] | 0.6673 [0.6214, 0.7100] |
| Screened-8 ARD | 50 | 0.2353 [0.2221, 0.2542] | 0.6331 [0.5521, 0.6921] |

## Verification and scope

The independent audit verified 108 conditions, 6,156 per-draw metric rows and 8,856 per-case probability summaries. Every condition covered the exact same 82 row identifiers. It reconstructed the normalized likelihood independently, checked probability ranges and mass normalization, verified truth labels and training-only supports against input hashes, and recomputed proper scores, AUC, classification metrics and ECE using scikit-learn and separate formulas.

The maximum probability-sum discrepancy was 2.22e-15. The maximum scikit-learn metric discrepancy was 2.22e-16. The reconstructed case-average posterior means and per-draw MAEs agreed with all 36 prior inverse conditions within 1.33e-15 and 1.94e-16, respectively. Independent pair-counting AUC calculations verified the 5,000-resample primary bootstrap.

The independent case bootstrap describes uncertainty for this fixed simulation split. It does not account for refitting on a new training design, anatomy changes, prior misspecification or uncertain non-target inputs. The noise draws repeat the same 82 truths and do not increase the number of independent test cases. Threshold exceedance of a synthetic simulator coefficient supplies no clinical outcome labels or clinical event-risk validation.

The initial run returned code 0 and emitted RuntimeWarning messages for bootstrap precision of constant baselines with no positive classifications. The code now leaves this undefined quantity as NaN without requesting a quantile from an empty finite sample. The corrected run returned code 0 without warnings, and the independent audit returned code 0. The initial log is preserved.

## Files and reproduction

- `posterior_probabilities.npz` stores all probabilities, zero-noise posterior masses, GP grid means and SDs, paired noise, labels and source row IDs.
- `condition_summary.csv`, `metrics_by_draw.csv` and `probabilities_by_case.csv` retain every condition.
- `primary_metrics.csv`, `zero_noise_case_bootstrap.csv`, `paired_zero_noise_bootstrap.csv` and `baseline_metrics.csv` give performance and uncertainty.
- `reliability_zero_noise.csv`, `grid_resolution.csv`, `posterior_reconciliation.csv`, `settings.json` and `audit.json` give verification evidence.
- `threshold_exceedance.png` and `threshold_exceedance.pdf` show ROC, reliability, Brier and AUC sensitivity for the primary event.

From the project root, use the existing experiment virtual environment and redirect temporary and plotting caches to `work/results/risk_threshold/.runtime/`.

```powershell
.\work\results\_runtime\venv\Scripts\python.exe -B work/results/risk_threshold/run_threshold_analysis.py
.\work\results\_runtime\venv\Scripts\python.exe -B work/results/risk_threshold/audit_threshold_analysis.py
.\work\results\_runtime\venv\Scripts\python.exe -B work/results/risk_threshold/report_threshold_analysis.py
```

Figure caption. Synthetic exceedance of aᵥ above 1.0 with the training-range uniform prior. Panels a and b use the 82 observations without added noise and show ROC and reliability. Reliability bars are exact 95% binomial intervals in five fixed probability bins. Panels c and d show mean scores over 64 paired noise draws at each positive noise level, with 5th–95th percentile bands on the same test cases. Zero noise uses one realization. The dotted Brier reference is the uniform-grid prior score.
