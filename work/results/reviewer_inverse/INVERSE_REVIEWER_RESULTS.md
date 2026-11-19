# Reviewer Issue 2 · conditional inverse recovery

The robustness run evaluated all 82 simulations from the same seed-7 holdout as the paper run. The full 45-input isotropic and screened eight-input ARD Matérn-5/2 GPs used the same 325 training simulations and one optimizer start per model. Each posterior varies only `a,v` at 400 equally spaced grid points and fixes the other emulator inputs to their known simulation values. The observation was the held-out `EDV,lv`, with Gaussian noise added at a known standard deviation. The likelihood adds the observation variance to the GP predictive variance at each grid point. The point estimate is the posterior mean. The nominal 95% interval is the smallest interval enclosing the highest posterior mass points used to attain 95% mass.

The two uniform priors use the training 1st–99th percentiles (0.52314944–1.48949560) and training minimum and maximum (0.500607–1.499780). The percentile grid excludes three held-out truths (zero-based rows 57, 76 and 390), which remain in the error and coverage denominators. The wider grid contains all 82. Its extrema happen to match those of the complete data. Corresponding no-observation grid-midpoint MAEs were 0.25208 and 0.25312. The training-mean MAE was 0.24817. The nominal 95% uniform prior widths were 0.91803 and 0.94921.

The primary schedule used 0, 2, 5, 10, 25 and 50% of the training EDV SD (14.1212 mL). The second schedule used 0, 0.5, 1 and 2 times each emulator's mean training leave-one-out predictive SD, computed from the inverse training covariance with the fitted hyperparameters held fixed. Those reference SDs were 3.8649 mL (full-input GP) and 6.4173 mL (screened GP). At 2–10% of EDV SD, observation noise added only 0.282–1.412 mL. Using the reference emulator SDs as a scale, even the upper end changes the combined likelihood SD by about 6.5% and 2.4%, respectively. The two GP configurations receive the same absolute noise in the EDV-scaled schedule and different absolute noise at a given positive ratio in the emulator-scaled schedule.

Each nonzero condition used 64 independent vectors of standard-normal noise, paired by case and draw across models, grids and levels (seed 11). The zero-noise run has one unique realization. The CSV reports averages and 5th and 95th percentiles across noise realizations for the same held-out simulations. Exact 95% Clopper–Pearson coverage intervals use 82 held-out cases separately in each noise realization. Repeated measurements of the same 82 simulations make the across-draw percentiles and the per-draw binomial intervals different quantities.

## Results

All values in the table use the training percentile grid. Positive-noise rows show means across 64 paired draws. Edge modes are posterior modes in the outermost 10 grid points at either end. Interval contact counts whether the 95% envelope reaches either endpoint.

| Observation noise | Absolute SD, full / screened (mL) | MAE, full / screened | 95% coverage, full / screened | Mean width, full / screened | Edge modes, full / screened |
|---|---:|---:|---:|---:|---:|
| None | 0 / 0 | 0.1820 / 0.2261 | 92.7% / 92.7% | 0.7479 / 0.8408 | 32.9% / 29.3% |
| 10% of training EDV SD | 1.412 / 1.412 | 0.1871 / 0.2268 | 92.1% / 92.3% | 0.7671 / 0.8438 | 38.5% / 31.9% |
| 50% of training EDV SD | 7.061 / 7.061 | 0.2294 / 0.2382 | 92.1% / 91.5% | 0.8751 / 0.8798 | 59.0% / 44.1% |
| 1× training LOO emulator SD | 3.865 / 6.417 | 0.2087 / 0.2369 | 91.9% / 91.5% | 0.8298 / 0.8761 | 46.9% / 42.8% |
| 2× training LOO emulator SD | 7.730 / 12.835 | 0.2322 / 0.2454 | 92.0% / 91.6% | 0.8802 / 0.9003 | 61.2% / 55.6% |

Without added noise on the percentile grid, both emulators covered 76/82 cases (92.7%, exact 95% binomial interval 84.8–97.3%). In the 50%-of-EDV condition, the first noise realization covered 75/82 for the full GP (91.5%, exact interval 83.2–96.5%) and 74/82 for the screened GP (90.2%, exact interval 81.7–95.7%). Across the 64 draws in that condition, the middle 90% of observed coverages was 89.0–93.9% and 88.0–95.1%, respectively. Midpoint-relative MAE improvements fell from 27.8% to 9.0% for the full GP and 10.3% to 5.5% for the screened GP. The 95% intervals touched a grid endpoint in 95.1% and 96.3% of cases at zero noise and 97.7% and 97.8% on average at 50% EDV noise. Coverage near 95% can coexist with wide and prior-limited intervals.

On the full training range, zero-noise MAEs were 0.1813/0.2266 and the coverage counts were 78/82 (95.1%, exact interval 88.0–98.7%) and 77/82 (93.9%, exact interval 86.3–98.0%). At 50% EDV noise, mean MAEs were 0.2292/0.2385, interval width 0.9023/0.9074, coverage 95.2%/94.5%, and boundary mode rates 57.8%/42.5%. The similar MAEs across grids and high boundary rates both matter. In example case 357, the full GP’s posterior mean changes from 1.25443 to 1.26153 when the grid widens, against truth 1.25503. Its highest posterior point is the upper endpoint in both grids. Case 57 has truth 0.515913, which the percentile grid excludes. The full GP’s wider-grid interval contains that truth despite a posterior mean of 0.93955.

## Comparison with the prior analysis

The original manuscript’s 40-case noise analysis, as described by the reviewer, reported only 2–10% EDV noise. The previously regenerated 82-case paper run used a single noise realization, the whole dataset to define EDV SD (14.408 mL) and the two grid ranges, and reported a percentile-grid zero-noise MAE of 0.18200/0.22612 with 76/82 covered by both models. The matching robustness figures were 0.18201/0.22614 and 76/82. At 50% EDV noise the prior single-draw MAE was 0.23128/0.24256 for the percentile grid, compared with 0.22944/0.23819 when averaged across 64 draws using training-only sensitivity scales and percentile limits. The runs share the inverse training/test split and each has one GP fit per configuration.

The full GP had smaller average errors across all common absolute noise levels in this split. The input set and kernel anisotropy change together in this comparison. The wider prior reduced structural noncoverage by including all held-out truths in this dataset. Mode and interval contact statistics show that uncertainty remains sensitive to prior support. The benchmark addresses conditional recovery in one simulated anatomy under modeled observation noise, with the other emulator inputs known.

## Figure 9 caption

**Conditional recovery of \(a_v\) from LV end-diastolic volume.** Panels a–c report mean absolute error, coverage of the nominal 95% posterior envelope, and the share of posterior modes in the outermost 10 grid points at either end, against added Gaussian observation SD as a percentage of the training-set EDV SD. Panel d rescales noise by each GP’s mean training leave-one-out predictive SD. Lines show means over 64 paired noise realizations (one at zero noise). Shading shows the 5th–95th percentile across noise draws of results from the same 82 cases. Horizontal dotted lines show the full-range midpoint MAE in a and d and 95% nominal coverage in b. Panels e–f show zero-noise posterior densities for the first seed-7 holdout case (row 357) and the smallest row ID with truth outside the percentile grid (row 57). The vertical dotted line gives the known parameter value. Solid and dashed lines use the training percentile and training range priors.

## Reproduction and outputs

Run from the project directory after the paper workflow has prepared the environment and extracted inputs.

The final run exited successfully. The two convergence warnings refer to the screened GP's length scales for PCa and Aeff,a. Both length scales reached the specified upper bound.

```powershell
$runtime = (Resolve-Path 'work/results/_runtime').Path
$env:MPLCONFIGDIR = Join-Path $runtime 'matplotlib'
$env:TEMP = Join-Path $runtime 'tmp'
$env:TMP = Join-Path $runtime 'tmp'
$env:PYTHONWARNINGS = 'always'
$env:PYTHONIOENCODING = 'utf-8'
& .\work\results\_runtime\venv\Scripts\python.exe -B .\work\results\reviewer_inverse\run_inverse_robustness.py
```

- [Summary by condition](inverse_robustness_summary.csv)
- [All per-draw metrics and exact coverage intervals](inverse_robustness_by_draw.csv)
- [All per-case averages and grid flags](inverse_robustness_by_case.csv)
- [Split IDs, fitted hyperparameters, input hashes and software](inverse_robustness_metadata.json)
- [Figure 9 (PDF)](figure9_inverse_robustness.pdf)
- [Figure 9 (PNG)](figure9_inverse_robustness.png)
- [Run log](run_inverse_robustness.log)
