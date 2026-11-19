"""Make readable figures and a bounded report from verified corrected-domain outputs."""

import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    verification = json.loads((HERE / "verification.json").read_text(encoding="utf-8"))
    assert verification["status"] == "PASS"
    status = pd.read_csv(HERE / "domain_status_by_repeat.csv")
    correlation = pd.read_csv(HERE / "domain_correlations_by_repeat_and_fold.csv")
    stress = pd.read_csv(HERE / "stress_summary_dimensionless.csv").set_index("scenario")
    physical = pd.read_csv(HERE / "stress_metrics_by_output.csv")
    levels = ["supported", "near-boundary", "outside-local-support"]
    metrics = ["mean_normalized_abs_error20", "mean_dimensionless_width95_20"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.1))
    for ax, metric, label, panel in zip(axes, metrics, ["Mean absolute error / training output SD", "Mean 95% interval width / training output SD"], ["a", "b"]):
        summary = status.groupby("support_status")[metric].agg(["mean", "min", "max"]).loc[levels]
        x = np.arange(3)
        ax.bar(x, summary["mean"], color=["#1f6d7a", "#69a9a3", "#b8d9c2"], width=.65)
        ax.errorbar(x, summary["mean"], yerr=np.vstack([summary["mean"]-summary["min"], summary["max"]-summary["mean"]]), color="black", fmt="none", capsize=4, linewidth=1)
        ax.set_xticks(x, ["Supported", "Near threshold", "Above threshold"], rotation=15)
        ax.set_ylabel(label)
        ax.set_title(f"{panel}  Local-design distance status")
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle("407 source simulations · three separate five-fold partitions", fontsize=11)
    fig.tight_layout()
    fig.savefig(HERE / "domain_monitoring_corrected.png", dpi=300, bbox_inches="tight")
    fig.savefig(HERE / "domain_monitoring_corrected.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.1))
    scenario_order = ["random_seed42", "radial_design"]
    for ax, col, label, panel in zip(axes, ["mean_nrmse_common_training_sd", "mean_dimensionless_width95_common_training_sd"],
                                   ["Mean RMSE / common training output SD", "Mean interval width / common training output SD"], ["a", "b"]):
        ax.bar([0, 1], stress.loc[scenario_order, col], color=["#1f6d7a", "#b97248"], width=.60)
        ax.set_xticks([0, 1], ["Random seed 42", "Radial design"])
        ax.set_ylabel(label)
        ax.set_title(f"{panel}  325 training / 82 test per scenario")
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle("Common scales use only 259 rows in both training sets", fontsize=11)
    fig.tight_layout()
    fig.savefig(HERE / "design_stress_corrected.png", dpi=300, bbox_inches="tight")
    fig.savefig(HERE / "design_stress_corrected.pdf", bbox_inches="tight")
    plt.close(fig)

    repeat = correlation[correlation.level.eq("repeat")]
    rho_error = repeat[repeat.x.eq("nn_distance") & repeat.y.eq("mean_abs_error_over_train_sd_20")].sort_values("repeat")
    rho_width = repeat[repeat.x.eq("nn_distance") & repeat.y.eq("mean_width95_over_train_sd_20")].sort_values("repeat")
    random, radial = stress.loc["random_seed42"], stress.loc["radial_design"]
    edv = physical[physical.output.eq("EDV,lv")].set_index("scenario")
    lines = [
        "# Corrected domain-monitoring and design-stress results", "",
        "This report contains new, harmonized experiments. It preserves the canonical manuscript and all imported results.", "",
        "## Protocol", "",
        "The local-support analysis uses the harmonized 20-output independent scalar isotropic Matérn-5/2 GP bank, with seeds 42, 43 and 44 defining three five-fold partitions. Each GP uses the deterministic initialization plus three optimizer restarts. Input standardization, nearest-neighbour thresholds and output-SD normalization use the corresponding training fold only. The 1,221 repeat-case records are repeated evaluations of 407 simulations, not 1,221 independent subjects.", "",
        "Support thresholds are the 80th and 95th percentiles of the training self-excluded nearest-neighbour distances. The saved case-level status is an empirical simulation-design diagnostic. Error and interval width are divided by their own training-fold output SD before aggregation. Correlations are descriptive by repeat and by fold; no pooled repeated-case p-values are reported.", "",
        "## Local-support results", "",
        "| Seed | Status | Cases | Mean normalized absolute error | Mean dimensionless 95% width | Mean output coverage |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for seed in [42, 43, 44]:
        for level in levels:
            row = status[status.seed.eq(seed) & status.support_status.eq(level)].iloc[0]
            lines.append(f"| {seed} | {level} | {int(row.unique_cases)} | {row.mean_normalized_abs_error20:.4f} | {row.mean_dimensionless_width95_20:.4f} | {100*row.mean_coverage_fraction20:.2f}% |")
    lines += ["", "The distance–mean normalized absolute-error correlations across the three partitions were "
              + ", ".join(f"{row.spearman_rho_descriptive:.4f}" for row in rho_error.itertuples()) + ". "
              + "The distance–mean dimensionless interval-width correlations were "
              + ", ".join(f"{row.spearman_rho_descriptive:.4f}" for row in rho_width.itertuples()) + ".", "",
              "Ranges/error bars in the figure span the three partition summaries. They are not independent-case confidence intervals and do not establish that a governance action improves an outcome.", "",
              "## Empirical-design stress test", "",
              "The random seed 42 split and radial-design split each use exactly 325 training and 82 test cases. The radial score is computed from input coordinates only, using empirical full-design min–max coordinates. It is a design-based stress test, not a physiological validity boundary or clinical OOD benchmark. The two test cohorts share 16 cases.", "",
              "A common dimensionless reference uses population output SDs from the 259 rows belonging to both training sets. Thus no output from either test cohort determines that common reference. Each GP still uses its own 325 training cases for fitting.", "",
              "| Scenario | Mean R² | Mean coverage | Mean normalized RMSE | Mean dimensionless 95% width |",
              "|---|---:|---:|---:|---:|",
              f"| Random seed 42 | {random.mean_r2:.4f} | {100*random.mean_coverage95:.2f}% | {random.mean_nrmse_common_training_sd:.4f} | {random.mean_dimensionless_width95_common_training_sd:.4f} |",
              f"| Radial design | {radial.mean_r2:.4f} | {100*radial.mean_coverage95:.2f}% | {radial.mean_nrmse_common_training_sd:.4f} | {radial.mean_dimensionless_width95_common_training_sd:.4f} |", "",
              f"Relative increases were {100*verification['stress']['nrmse_common_training_reference_relative_increase']:.2f}% in mean normalized RMSE and {100*verification['stress']['dimensionless_width_common_training_reference_relative_increase']:.2f}% in mean dimensionless interval width. For EDV alone, physical interval widths were {edv.loc['random_seed42','mean_width95_physical']:.4f} and {edv.loc['radial_design','mean_width95_physical']:.4f} mL ({100*verification['stress']['edv_physical_width_relative_increase']:.2f}% increase).", "",
              "This corrects the earlier mixed-unit averaging issue. Physical intervals remain available separately for every output; pressure, volume and pressure-derivative widths are not averaged in physical units.", "",
              "## Verification and limits", "",
              "Independent verification reconstructs all 40 stress posteriors from saved hyperparameters with the optimizer disabled, recomputes every metric, and checks all 15 folds of distance/threshold/normalization records. Synthetic unit-rescaling tests verify invariant standardized distances and dimensionless metrics. A further EDV GP refit after multiplying its targets by 1,000 verifies the normalization-and-fit path. All checks passed.", "",
              "The stress test compares one random cohort with one radial cohort; their populations and training sets differ. It does not estimate a causal effect of distance or evaluate a deployed decision policy. The GP bank has independent scalar outputs and no trained cross-output covariance. The nearest-neighbour score may track uncertainty without identifying every high-error case. Additional anatomies and clinical data are outside this experiment.", "",
              "Commands and exit codes: command_exits.jsonl. Fitted stress kernels and convergence messages: stress_gp_kernels.csv and stress_warnings.csv. GP OOF fit-level diagnostics are retained in the sibling extval/gp directory. Exact provenance and verification tolerances: environment.json, oof_settings.json, stress_settings.json and verification.json.", ""]
    (HERE / "CORRECTED_DOMAIN_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("Created corrected-domain report and four figure files.")


if __name__ == "__main__":
    started, code, error = datetime.now(timezone.utc).isoformat(), 0, None
    try:
        main()
    except BaseException:
        code, error = 1, traceback.format_exc()
        raise
    finally:
        with (HERE / "command_exits.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
                                     "command": [sys.executable, *sys.argv], "exit_code": code, "error": error}) + "\n")
