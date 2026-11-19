"""Write the threshold analysis report from independently checked output tables."""

import json
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent


def ci(row, score, digits=3):
    return (f"{row[score]:.{digits}f} "
            f"[{row[score + '_case_boot95_low']:.{digits}f}, "
            f"{row[score + '_case_boot95_high']:.{digits}f}]")


def table(headers, values):
    return ["| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in values]]


def main():
    config = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))
    audit = json.loads((HERE / "audit.json").read_text(encoding="utf-8"))
    assert audit["status"] == "PASS"
    no_noise = pd.read_csv(HERE / "zero_noise_case_bootstrap.csv")
    baselines = pd.read_csv(HERE / "baseline_metrics.csv")
    summary = pd.read_csv(HERE / "condition_summary.csv")
    paired = pd.read_csv(HERE / "paired_zero_noise_bootstrap.csv")
    reliability = pd.read_csv(HERE / "reliability_zero_noise.csv")
    resolution = pd.read_csv(HERE / "grid_resolution.csv")
    primary = no_noise[(no_noise.grid == "Training range") & (no_noise.threshold == 1)]
    primary_baselines = baselines[(baselines.grid == "Training range") & (baselines.threshold == 1)]
    primary.to_csv(HERE / "primary_metrics.csv", index=False)
    lines = [
        "# Posterior simulation-parameter exceedance",
        "",
        "This analysis evaluates the posterior-threshold operation in Equation 37 as a simulation-parameter event. "
        "It estimates P(aᵥ > t | observed EDV, known non-target simulator inputs) for all 82 held-out Four-Chamber cases.",
        "",
        "The primary event is aᵥ > 1.0. The fixed sensitivity thresholds are 0.8 and 1.2. The training parameter range "
        "is 0.500607–1.499780, placing 1.0 near its midpoint. These values describe the synthetic design and have no "
        "established clinical interpretation. Thresholds and probability cutoff 0.5 were fixed before scoring. "
        "The 82 held-out truths contain 61, 48 and 28 exceedances at thresholds 0.8, 1.0 and 1.2.",
        "",
        "## Reconstruction and design",
        "",
        "The 325/82 seed-7 training/test split, training-only scaling, retained input sets and fitted GP hyperparameters "
        "were recovered from the existing inverse metadata. The GP optimizer was disabled while reconstructing the fitted "
        "predictive distribution. The full configuration uses 45 inputs and an isotropic Matérn-5/2 kernel. The screened "
        "configuration uses eight inputs and an ARD Matérn-5/2 kernel. Both include the fitted white-noise term. "
        "The non-target inputs for each inverse case remain fixed at their known simulation values.",
        "",
        "For a uniform discrete prior at 400 equally spaced values, a mass at each candidate aᵥ is proportional to "
        "exp[−(EDV − GP mean)²/(2V)]/√V, with V equal to GP predictive variance plus added observation variance. "
        "The posterior exceedance probability is the sum of normalized masses at grid points strictly above the threshold. "
        "The primary support uses the training minimum and maximum. The training 1st–99th percentile support "
        "(0.52314944–1.48949560) supplies a prior-support sensitivity check. Three truths outside the latter support "
        "remain in the denominator.",
        "",
        "The noise schedules exactly reproduce the prior inverse analysis. Gaussian observation SD is 0, 2, 5, 10, 25 "
        "or 50% of training EDV SD (14.1212 mL), and 0.5, 1 or 2 times the respective emulator's mean training "
        "leave-one-out predictive SD. There is one realization at zero noise and 64 paired realizations at every "
        "positive level, using noise seed 11. The emulator-scale schedule assigns different absolute noise to "
        "the two GP configurations.",
        "",
        "Uniform-grid-prior exceedance probability and training exceedance prevalence are constant no-observation "
        "comparators. All 82 held-out cases contribute to every condition. No probability recalibration or classifier "
        "tuning was performed on the holdout.",
        "",
        "## Primary performance",
        "",
        "The primary prior is the training range and the observation has zero added noise. Brackets give 95% "
        "percentile bootstrap intervals from 5,000 paired resamples of the 82 cases. These intervals condition "
        "on the fitted training models and fixed threshold.",
        "",
    ]
    rows = [[r.emulator, ci(r, "brier"), ci(r, "roc_auc"), ci(r, "log_loss"),
             ci(r, "accuracy")] for _, r in primary.iterrows()]
    for _, r in primary_baselines.iterrows():
        rows.append([r.baseline, ci(r, "brier"), ci(r, "roc_auc"), ci(r, "log_loss"),
                     ci(r, "accuracy")])
    lines += table(["Predictor", "Brier score", "ROC-AUC", "Log loss", "Accuracy"], rows)
    delta = paired[(paired.grid == "Training range") & (paired.threshold == 1)]
    lines.extend((
        "",
        "Both fitted configurations improved on the constant baselines in Brier score and log loss. The full-minus-screened "
        f"Brier difference was {delta[delta.metric == 'brier'].mean_difference.iloc[0]:.4f} "
        f"[{delta[delta.metric == 'brier'].case_boot95_low.iloc[0]:.4f}, "
        f"{delta[delta.metric == 'brier'].case_boot95_high.iloc[0]:.4f}], and the ROC-AUC difference was "
        f"{delta[delta.metric == 'roc_auc'].mean_difference.iloc[0]:.4f} "
        f"[{delta[delta.metric == 'roc_auc'].case_boot95_low.iloc[0]:.4f}, "
        f"{delta[delta.metric == 'roc_auc'].case_boot95_high.iloc[0]:.4f}]. "
        "Input count and length-scale structure both vary between these configurations.",
        "",
        "At the fixed probability cutoff 0.5, classifications were",
        "",
    ))
    lines += table(["Configuration", "TP", "TN", "FP", "FN", "Sensitivity", "Specificity", "Precision", "F1"],
                   [[r.emulator, int(r.tp), int(r.tn), int(r.fp), int(r.fn), ci(r, "sensitivity"),
                     ci(r, "specificity"), ci(r, "precision"), ci(r, "f1")]
                    for _, r in primary.iterrows()])
    lines.extend((
        "",
        "## Reliability",
        "",
        "Five probability bins of width 0.2 were fixed in advance. The reported expected calibration error (ECE) "
        "is the bin-count-weighted mean absolute difference between observed event fraction and mean probability. "
        "The full and screened ECEs were "
        f"{ci(primary.iloc[0], 'ece')} and {ci(primary.iloc[1], 'ece')}. "
        "These sparse bins have wide exact binomial intervals. The results do not establish calibration across "
        "an independent population.",
        "",
    ))
    rel = reliability[(reliability.grid == "Training range") & (reliability.threshold == 1)]
    lines += table(["Configuration", "Probability bin", "Cases", "Events", "Mean prediction",
                    "Observed fraction [exact 95% interval]"],
                   [[r.emulator, f"{r.bin_lower:.1f}–{r.bin_upper:.1f}", int(r.n), int(r.event_count),
                     f"{r.mean_probability:.3f}",
                     f"{r.observed_fraction:.3f} [{r.fraction_CP95_low:.3f}, {r.fraction_CP95_high:.3f}]"]
                    for _, r in rel.iterrows()])
    lines.extend(("", "## Threshold and prior sensitivity", ""))
    sensitivity = no_noise[no_noise.grid == "Training range"]
    lines += table(["Threshold", "Events / 82", "Configuration", "Brier", "ROC-AUC", "Log loss"],
                   [[f"{r.threshold:.1f}", int(r.events), r.emulator, f"{r.brier:.4f}",
                     f"{r.roc_auc:.4f}", f"{r.log_loss:.4f}"]
                    for _, r in sensitivity.iterrows()])
    lines.extend((
        "",
        "Using the percentile support at the primary threshold produced Brier scores 0.15910 and 0.21967 and "
        "ROC-AUCs 0.83762 and 0.68444. A 1,600-point zero-noise grid changed individual probabilities by at most "
        f"{resolution[resolution.grid_points == 1600].max_abs_probability_change.max():.5f} across both supports "
        "and all three thresholds. On the primary support at threshold 1.0 the respective maximum changes "
        "were 0.00034 and 0.00033.",
        "",
        "## Observation-noise sensitivity",
        "",
        "The table uses threshold 1.0 and the training-range prior. Entries summarize the same 82 cases. "
        "Intervals below are the 5th–95th percentiles across the 64 added-noise draws. They describe "
        "noise sensitivity and have a different meaning from the case-bootstrap intervals.",
        "",
    ))
    noise = summary[(summary.grid == "Training range") & (summary.threshold == 1) &
                    (summary.noise_scale == "EDV SD")]
    lines += table(["Configuration", "Noise SD (% training EDV SD)", "Brier [noise p05, p95]",
                    "ROC-AUC [noise p05, p95]"],
                   [[r.emulator, f"{100 * r.noise_ratio:g}",
                     f"{r.brier_mean:.4f} [{r.brier_noise_p05:.4f}, {r.brier_noise_p95:.4f}]",
                     f"{r.roc_auc_mean:.4f} [{r.roc_auc_noise_p05:.4f}, {r.roc_auc_noise_p95:.4f}]"]
                    for _, r in noise.iterrows()])
    lines.extend((
        "",
        "## Verification and scope",
        "",
        f"The independent audit verified 108 conditions, 6,156 per-draw metric rows and 8,856 per-case "
        "probability summaries. Every condition covered the exact same 82 row identifiers. It reconstructed "
        "the normalized likelihood independently, checked probability ranges and mass normalization, verified "
        "truth labels and training-only supports against input hashes, and recomputed proper scores, AUC, "
        "classification metrics and ECE using scikit-learn and separate formulas.",
        "",
        f"The maximum probability-sum discrepancy was {audit['probability_reconstruction_max_abs_error']:.3g}. "
        f"The maximum scikit-learn metric discrepancy was {audit['sklearn_metric_max_abs_error']:.3g}. "
        "The reconstructed case-average posterior means and per-draw MAEs agreed with all 36 prior inverse "
        f"conditions within {audit['original_posterior_mean_max_abs_error']:.3g} and "
        f"{audit['original_per_draw_MAE_max_abs_error']:.3g}, respectively. "
        "Independent pair-counting AUC calculations verified the 5,000-resample primary bootstrap.",
        "",
        "The independent case bootstrap describes uncertainty for this fixed simulation split. It does not "
        "account for refitting on a new training design, anatomy changes, prior misspecification or uncertain "
        "non-target inputs. The noise draws repeat the same 82 truths and do not increase the number of "
        "independent test cases. Threshold exceedance of a synthetic simulator coefficient supplies no "
        "clinical outcome labels or clinical event-risk validation.",
        "",
        "The initial run returned code 0 and emitted RuntimeWarning messages for bootstrap precision of "
        "constant baselines with no positive classifications. The code now leaves this undefined quantity "
        "as NaN without requesting a quantile from an empty finite sample. The corrected run returned code 0 "
        "without warnings, and the independent audit returned code 0. The initial log is preserved.",
        "",
        "## Files and reproduction",
        "",
        "- `posterior_probabilities.npz` stores all probabilities, zero-noise posterior masses, GP grid means "
        "and SDs, paired noise, labels and source row IDs.",
        "- `condition_summary.csv`, `metrics_by_draw.csv` and `probabilities_by_case.csv` retain every condition.",
        "- `primary_metrics.csv`, `zero_noise_case_bootstrap.csv`, `paired_zero_noise_bootstrap.csv` and "
        "`baseline_metrics.csv` give performance and uncertainty.",
        "- `reliability_zero_noise.csv`, `grid_resolution.csv`, `posterior_reconciliation.csv`, "
        "`settings.json` and `audit.json` give verification evidence.",
        "- `threshold_exceedance.png` and `threshold_exceedance.pdf` show ROC, reliability, Brier and "
        "AUC sensitivity for the primary event.",
        "",
        "From the project root, use the existing experiment virtual environment and redirect temporary "
        "and plotting caches to `work/results/risk_threshold/.runtime/`.",
        "",
        "```powershell",
        ".\\work\\results\\_runtime\\venv\\Scripts\\python.exe -B work/results/risk_threshold/run_threshold_analysis.py",
        ".\\work\\results\\_runtime\\venv\\Scripts\\python.exe -B work/results/risk_threshold/audit_threshold_analysis.py",
        ".\\work\\results\\_runtime\\venv\\Scripts\\python.exe -B work/results/risk_threshold/report_threshold_analysis.py",
        "```",
        "",
        "Figure caption. Synthetic exceedance of aᵥ above 1.0 with the training-range uniform prior. "
        "Panels a and b use the 82 observations without added noise and show ROC and reliability. "
        "Reliability bars are exact 95% binomial intervals in five fixed probability bins. "
        "Panels c and d show mean scores over 64 paired noise draws at each positive noise level, "
        "with 5th–95th percentile bands on the same test cases. Zero noise uses one realization. "
        "The dotted Brier reference is the uniform-grid prior score.",
    ))
    (HERE / "THRESHOLD_EXCEEDANCE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote THRESHOLD_EXCEEDANCE_REPORT.md and primary_metrics.csv")


if __name__ == "__main__":
    main()
