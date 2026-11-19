"""Recompute corrected-domain metrics and distances independently from saved records."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import KFold, train_test_split
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "_runtime/data/fourchamber"
Z = 1.959963984540054


def read_json(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def write_json(name, data):
    (HERE / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def check_stress(X, Y, names):
    predictions = pd.read_csv(HERE / "stress_predictions.csv")
    metrics = pd.read_csv(HERE / "stress_metrics_by_output.csv")
    kernels = pd.read_csv(HERE / "stress_gp_kernels.csv")
    membership = pd.read_csv(HERE / "stress_split_membership.csv")
    reference = pd.read_csv(HERE / "stress_common_training_reference.csv").set_index("output")
    settings = read_json("stress_settings.json")
    assert len(predictions) == 2 * 82 * 20 and len(metrics) == len(kernels) == 40
    assert not predictions.duplicated(["scenario", "case_id", "output"]).any()
    assert (kernels.optimizer_starts == 4).all() and (kernels.optimizer_random_state == 0).all()
    random_train, random_test = train_test_split(np.arange(len(X)), test_size=82, random_state=42)
    u = (X - X.min(axis=0)) / np.ptp(X, axis=0)
    radius = np.sqrt(np.square(2 * u - 1).mean(axis=1))
    radial_test = np.sort(np.argsort(radius, kind="stable")[-82:])
    radial_train = np.setdiff1d(np.arange(len(X)), radial_test)
    common = np.intersect1d(random_train, radial_train)
    assert len(common) == settings["common_reference_n"] == 259
    assert set(common).isdisjoint(set(random_test) | set(radial_test))
    np.testing.assert_array_equal(np.flatnonzero(membership.common_training_reference), common)
    np.testing.assert_allclose(membership.empirical_radial_design_score, radius, rtol=0, atol=1e-14)
    common_sd = Y[common].std(axis=0, ddof=0)
    np.testing.assert_allclose(reference.loc[names].common_training_y_sd, common_sd, rtol=1e-13, atol=1e-13)
    metric_errors, prediction_errors, variance_errors = [], [], []
    for scenario, train, test in [("random_seed42", np.sort(random_train), np.sort(random_test)),
                                  ("radial_design", radial_train, radial_test)]:
        mean, scale = X[train].mean(axis=0), X[train].std(axis=0, ddof=0)
        for j, output in enumerate(names):
            group = predictions[predictions.scenario.eq(scenario) & predictions.output.eq(output)].sort_values("case_id")
            np.testing.assert_array_equal(group.case_id.to_numpy(), test)
            truth, pred, sd = group.y_true.to_numpy(), group.y_pred.to_numpy(), group.y_std.to_numpy()
            np.testing.assert_allclose(truth, Y[test, j], rtol=0, atol=1e-12)
            own_sd = Y[train, j].std(ddof=0)
            np.testing.assert_allclose(group.train_y_sd, own_sd, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(group.common_training_y_sd, common_sd[j], rtol=1e-13, atol=1e-13)
            error = pred - truth
            independent = {
                "n_test": 82, "rmse": np.sqrt(np.square(error).mean()), "mae": np.abs(error).mean(),
                "r2": 1 - np.square(error).sum() / np.square(truth - truth.mean()).sum(),
                "coverage95": (np.abs(error) <= Z * sd).mean(), "mean_width95_physical": 2 * Z * sd.mean(),
                "rmse_over_train_sd": np.sqrt(np.square(error).mean()) / own_sd,
                "mae_over_train_sd": np.abs(error).mean() / own_sd,
                "mean_width95_over_train_sd": 2 * Z * sd.mean() / own_sd,
                "rmse_over_common_training_sd": np.sqrt(np.square(error).mean()) / common_sd[j],
                "mae_over_common_training_sd": np.abs(error).mean() / common_sd[j],
                "mean_width95_over_common_training_sd": 2 * Z * sd.mean() / common_sd[j],
            }
            saved = metrics[metrics.scenario.eq(scenario) & metrics.output.eq(output)].iloc[0]
            metric_errors.extend(abs(float(saved[key]) - float(value)) for key, value in independent.items())
            fit = kernels[kernels.scenario.eq(scenario) & kernels.output.eq(output)].iloc[0]
            covariance = ConstantKernel(float(fit.constant_variance)) * Matern(float(fit.length_scale), nu=2.5) + WhiteKernel(float(fit.white_noise_variance))
            # Reconstruct the analytical posterior from saved hyperparameters; no optimizer is run.
            model = GaussianProcessRegressor(kernel=covariance, optimizer=None, normalize_y=True, alpha=1e-10)
            with threadpool_limits(limits=1):
                model.fit((X[train] - mean) / scale, Y[train, j])
                independent_mean, independent_sd = model.predict((X[test] - mean) / scale, return_std=True)
            prediction_errors.append(float(np.max(np.abs(independent_mean - pred)) / own_sd))
            variance_errors.append(float(np.max(np.abs(independent_sd - sd)) / own_sd))
    assert max(metric_errors) < 1e-9
    assert max(prediction_errors) < 1e-7 and max(variance_errors) < 1e-7
    summary = pd.read_csv(HERE / "stress_summary_dimensionless.csv").set_index("scenario")
    mean_columns = {"mean_r2": "r2", "mean_coverage95": "coverage95",
                    "mean_nrmse_common_training_sd": "rmse_over_common_training_sd",
                    "mean_nmae_common_training_sd": "mae_over_common_training_sd",
                    "mean_dimensionless_width95_common_training_sd": "mean_width95_over_common_training_sd",
                    "mean_nrmse_own_training_sd": "rmse_over_train_sd",
                    "mean_dimensionless_width95_own_training_sd": "mean_width95_over_train_sd"}
    for name, metric in mean_columns.items():
        np.testing.assert_allclose(summary[name].sort_index(), metrics.groupby("scenario")[metric].mean().sort_index(), rtol=1e-13, atol=1e-13)
    random, radial = summary.loc["random_seed42"], summary.loc["radial_design"]
    edv = metrics[metrics.output.eq("EDV,lv")].set_index("scenario")
    per_output_rmse = metrics.pivot(index="output", columns="scenario", values="rmse")
    per_output_width = metrics.pivot(index="output", columns="scenario", values="mean_width95_physical")
    report = {
        "status": "PASS", "stress_prediction_rows": len(predictions), "multistart_gp_fits": len(kernels),
        "fixed_kernel_posterior_reconstructions": len(prediction_errors), "common_training_reference_n": len(common),
        "metric_max_abs_error": max(metric_errors),
        "saved_kernel_prediction_max_error_over_training_sd": max(prediction_errors),
        "saved_kernel_predictive_sd_max_error_over_training_sd": max(variance_errors),
        "random_test_n": 82, "radial_test_n": 82, "training_n_each": 325,
        "random_vs_radial_test_overlap": len(set(random_test) & set(radial_test)),
        "nrmse_common_training_reference_relative_increase": float(radial.mean_nrmse_common_training_sd / random.mean_nrmse_common_training_sd - 1),
        "dimensionless_width_common_training_reference_relative_increase": float(radial.mean_dimensionless_width95_common_training_sd / random.mean_dimensionless_width95_common_training_sd - 1),
        "edv_physical_width_relative_increase": float(edv.loc["radial_design", "mean_width95_physical"] / edv.loc["random_seed42", "mean_width95_physical"] - 1),
        "outputs_with_higher_radial_rmse": int((per_output_rmse.radial_design > per_output_rmse.random_seed42).sum()),
        "outputs_with_wider_radial_intervals": int((per_output_width.radial_design > per_output_width.random_seed42).sum()),
        "edv_random_rmse": float(edv.loc["random_seed42", "rmse"]),
        "edv_radial_rmse": float(edv.loc["radial_design", "rmse"]),
        "edv_random_coverage95": float(edv.loc["random_seed42", "coverage95"]),
        "edv_radial_coverage95": float(edv.loc["radial_design", "coverage95"]),
        "stress_warning_rows": len(pd.read_csv(HERE / "stress_warnings.csv")),
        "unit_rescaling_status": read_json("unit_rescaling_checks.json")["status"],
    }
    write_json("stress_verification.json", report)
    return report


def check_oof(X, Y, names):
    cases = pd.read_csv(HERE / "domain_case_records_by_repeat.csv").sort_values(["repeat", "case_id"])
    detailed = pd.read_csv(HERE / "domain_output_records_physical_and_dimensionless.csv")
    assert len(cases) == 1221 and cases.case_id.nunique() == 407 and len(detailed) == 24420
    assert cases.groupby("repeat").case_id.nunique().to_dict() == {0: 407, 1: 407, 2: 407}
    distance_errors, aggregate_errors, normalization_errors = [], [], []
    for repeat, seed in enumerate([42, 43, 44]):
        for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(X)):
            group = cases[cases["repeat"].eq(repeat) & cases.fold.eq(fold)].set_index("case_id").loc[te]
            scale, mean = X[tr].std(axis=0, ddof=0), X[tr].mean(axis=0)
            train = (X[tr] - mean) / scale
            test = (X[te] - mean) / scale
            matrix = cdist(train, train)
            np.fill_diagonal(matrix, np.inf)
            q80, q95 = np.quantile(matrix.min(axis=1), [.8, .95])
            distances = cdist(test, train).min(axis=1)
            distance_errors.extend(abs(group.nn_distance.to_numpy() - distances))
            distance_errors.extend(abs(group.train_nn_q80.to_numpy() - q80))
            distance_errors.extend(abs(group.train_nn_q95.to_numpy() - q95))
            statuses = np.where(distances <= q80, "supported", np.where(distances <= q95, "near-boundary", "outside-local-support"))
            np.testing.assert_array_equal(group.support_status, statuses)
            # Unit rescaling must preserve the standardized-distance/status diagnostic.
            factors = np.logspace(-3, 3, X.shape[1])
            converted = X * factors
            ctr = (converted[tr] - converted[tr].mean(axis=0)) / converted[tr].std(axis=0, ddof=0)
            cte = (converted[te] - converted[tr].mean(axis=0)) / converted[tr].std(axis=0, ddof=0)
            assert np.max(np.abs(cdist(cte, ctr).min(axis=1) - distances)) < 1e-10
            for case_id in te:
                records = detailed[detailed["repeat"].eq(repeat) & detailed.case_id.eq(case_id)].set_index("output").loc[names]
                sd = Y[tr].std(axis=0, ddof=0)
                normalization_errors.extend(abs(records.train_y_sd.to_numpy() - sd))
                np.testing.assert_allclose(records.y_true, Y[case_id], rtol=0, atol=1e-12)
                error = np.abs(records.y_pred.to_numpy() - Y[case_id])
                normalized_error = error / sd
                normalized_width = 2 * Z * records.y_std.to_numpy() / sd
                normalization_errors.extend(abs(records.abs_error_over_train_sd - normalized_error))
                normalization_errors.extend(abs(records.width95_over_train_sd - normalized_width))
                summary = group.loc[case_id]
                aggregate_errors.extend([abs(normalized_error.mean() - summary.mean_abs_error_over_train_sd_20),
                                         abs(normalized_width.mean() - summary.mean_width95_over_train_sd_20)])
    assert max(distance_errors) < 1e-10 and max(normalization_errors) < 1e-9 and max(aggregate_errors) < 1e-10
    corr = pd.read_csv(HERE / "domain_correlations_by_repeat_and_fold.csv")
    assert not any("p_value" in key for key in corr.columns)
    correlation_errors = []
    for row in corr.itertuples(index=False):
        group = cases[cases["repeat"].eq(row.repeat)]
        if row.level == "fold":
            group = group[group.fold.eq(row.fold)]
        expected = spearmanr(group[row.x], group[row.y]).statistic
        correlation_errors.append(abs(expected - row.spearman_rho_descriptive))
        assert group.case_id.nunique() == row.unique_cases
    assert max(correlation_errors) < 1e-12
    status = pd.read_csv(HERE / "domain_status_by_repeat.csv")
    for row in status.itertuples(index=False):
        group = cases[cases["repeat"].eq(row.repeat) & cases.support_status.eq(row.support_status)]
        assert len(group) == row.unique_cases
        np.testing.assert_allclose(group.mean_abs_error_over_train_sd_20.mean(), row.mean_normalized_abs_error20, rtol=1e-12)
        np.testing.assert_allclose(group.mean_width95_over_train_sd_20.mean(), row.mean_dimensionless_width95_20, rtol=1e-12)
        np.testing.assert_allclose(group.coverage_fraction20.mean(), row.mean_coverage_fraction20, rtol=1e-12)
    return {"status": "PASS", "unique_source_cases": 407, "repeat_case_records": len(cases),
            "repeat_case_output_records": len(detailed), "folds_verified": 15,
            "distance_threshold_max_abs_error": max(distance_errors),
            "normalization_max_abs_error": max(normalization_errors),
            "case_aggregate_max_abs_error": max(aggregate_errors),
            "descriptive_correlation_max_abs_error": max(correlation_errors),
            "unit_rescaled_distance_status_checks": "PASS for all15folds",
            "pooled_repeated_case_p_values_reported": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stress-only", action="store_true")
    args = parser.parse_args()
    start, exit_code, error = datetime.now(timezone.utc).isoformat(), 0, None
    try:
        X = pd.read_csv(DATA / "parameters.csv").to_numpy(float)
        outputs = pd.read_csv(DATA / "outputs.csv")
        stress = check_stress(X, outputs.to_numpy(float), list(outputs.columns))
        report = {"status": "PASS", "stress": stress}
        if not args.stress_only:
            report["oof"] = check_oof(X, outputs.to_numpy(float), list(outputs.columns))
            write_json("verification.json", report)
        print(json.dumps(report, indent=2))
    except BaseException:
        exit_code, error = 1, traceback.format_exc()
        raise
    finally:
        with (HERE / "command_exits.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"started_utc": start, "finished_utc": datetime.now(timezone.utc).isoformat(),
                                     "command": [sys.executable, *sys.argv], "exit_code": exit_code, "error": error}) + "\n")


if __name__ == "__main__":
    main()
