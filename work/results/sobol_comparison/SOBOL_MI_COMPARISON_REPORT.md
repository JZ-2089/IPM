# Numerical comparison of published LV-EDV Sobol effects and mutual information

## Source and extraction

The source is Strocchi et al. (2023), Supplementary File S12, Figure 1, first
panel, for the whole-organ LV end-diastolic volume output `EDV,lv`.  The panel
reports total-order Sobol effects averaged over 1,000 samples of the source GP
posterior.  PLOS supplies the plotted values as a 3,000 x 2,400 raster, not as a
numeric table.  We therefore digitised the 45 bars using the released parameter
order.  19 bars were above the raster
resolution; the remaining 26 were
treated as a tied, left-censored group below 0.0051.
Visible values have a one-pixel half-step of
0.0009.

## Concordance

Across all 45 inputs, the tie-aware Spearman correlation between digitised
total-order effects and mean training-fold MI was
**0.443**.  Across the 15
outer folds it averaged **0.348 +/-
0.100**, with range
**0.197 to 0.562**.  When
restricted to the 19 source effects that
were resolvable in the published raster, consensus correlation was
**0.359**.
These are descriptive partition-variation summaries, not independent-fold
confidence intervals.

The consensus source and MI top-eight sets shared **3
of 8** parameters (Jaccard 0.231); fold-specific
overlap averaged 3.27 and ranged from
2 to 5.  A pair of independent
eight-element sets drawn from 45 inputs would overlap by 1.42
parameters on average.  The consensus MI top-eight captured
77.7% of the summed
digitised total-order index mass.  This is not a percentage of output variance,
because total-order effects include interactions and need not sum to one.

## Ten largest published effects

| Input | Digitised total effect | Mean-MI rank | MI top eight |
|---|---:|---:|---:|
| `EDPshift,LV` | 0.4453 | 1.0 | 15/15 |
| `Rpulm` | 0.1974 | 2.0 | 14/15 |
| `Rsys` | 0.1718 | 3.0 | 14/15 |
| `EDPunload,RV` | 0.0915 | 16.0 | 2/15 |
| `a,v` | 0.0368 | 29.0 | 0/15 |
| `ca50,v` | 0.0179 | 18.0 | 1/15 |
| `bt,v` | 0.0162 | 37.0 | 0/15 |
| `nTRPN,a` | 0.0145 | 15.0 | 3/15 |
| `TrefLvRv` | 0.0128 | 4.0 | 11/15 |
| `TRPN50,v` | 0.0128 | 17.0 | 2/15 |

## Interpretation

The comparison shows concordance for the dominant loading and unloading
parameters, but weaker agreement for several passive or cellular effects.
This difference is expected because MI measures marginal dependence in each
training partition, whereas total-order Sobol effects include all interactions
under the source study's screened input design.  Twenty to 27 MI estimates per
fold were exactly zero, so all correlations were recomputed from numeric MI
values with average ranks for ties; the saved feature-selection ranks were not
used for correlation.
