"""Train and evaluate corrected domain diagnostics without changing canonical manuscript outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from joblib import Parallel, delayed, parallel_backend
from scipy.stats import spearmanr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import KFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1]
DATA = RESULTS / "_runtime/data/fourchamber"
OOF = HERE.parent / "gp/oof_predictions.csv"
SEEDS = [42, 43, 44]
Z95 = 1.959963984540054


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_data():
    parameters = pd.read_csv(DATA / "parameters.csv")
    outputs = pd.read_csv(DATA / "outputs.csv")
    X, Y = parameters.to_numpy(float), outputs.to_numpy(float)
    assert X.shape == (407, 45) and Y.shape == (407, 20)
    assert np.isfinite(X).all() and np.isfinite(Y).all()
    return parameters, outputs, X, Y


def make_gp():
    return GaussianProcessRegressor(
        kernel=ConstantKernel(1, (1e-3, 1e3)) * Matern(1, (1e-2, 1e5), nu=2.5)
        + WhiteKernel(.01, (1e-8, 1e1)),
        normalize_y=True, n_restarts_optimizer=3, random_state=0,
    )


def metric_record(truth, pred, sd, train_sd, common_sd):
    error = np.asarray(pred) - truth
    return {
        "n_test": len(truth), "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "r2": float(1 - np.sum(error ** 2) / np.sum((truth - np.mean(truth)) ** 2)),
        "coverage95": float(np.mean(np.abs(error) <= Z95 * sd)),
        "mean_width95_physical": float(np.mean(2 * Z95 * sd)),
        "rmse_over_train_sd": float(np.sqrt(np.mean(error ** 2)) / train_sd),
        "mae_over_train_sd": float(np.mean(np.abs(error)) / train_sd),
        "mean_width95_over_train_sd": float(np.mean(2 * Z95 * sd) / train_sd),
        "rmse_over_common_training_sd": float(np.sqrt(np.mean(error ** 2)) / common_sd),
        "mae_over_common_training_sd": float(np.mean(np.abs(error)) / common_sd),
        "mean_width95_over_common_training_sd": float(np.mean(2 * Z95 * sd) / common_sd),
    }


def stress_fit(scenario, j, output, X, Y, tr, te, common_sd):
    started = time.perf_counter()
    scaler = StandardScaler().fit(X[tr])
    gp = make_gp()
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gp.fit(scaler.transform(X[tr]), Y[tr, j])
        pred, sd = gp.predict(scaler.transform(X[te]), return_std=True)
    train_sd = float(Y[tr, j].std(ddof=0))
    truth = Y[te, j]
    metrics = {"scenario": scenario, "output": output, **metric_record(truth, pred, sd, train_sd, common_sd[j])}
    kernels = {
        "scenario": scenario, "output": output, "train_n": len(tr), "test_n": len(te),
        "optimizer_starts": 4, "optimizer_random_state": 0,
        "constant_variance": float(gp.kernel_.k1.k1.constant_value),
        "length_scale": float(gp.kernel_.k1.k2.length_scale),
        "white_noise_variance": float(gp.kernel_.k2.noise_level),
        "log_marginal_likelihood": float(gp.log_marginal_likelihood_value_),
        "kernel": str(gp.kernel_), "runtime_seconds": time.perf_counter() - started,
        "warnings_n": len(caught),
    }
    warning_rows = [{"scenario": scenario, "output": output, "category": warning.category.__name__,
                     "message": str(warning.message)} for warning in caught]
    predictions = [{"scenario": scenario, "case_id": int(idx), "output": output,
                    "y_true": float(y), "y_pred": float(mu), "y_std": float(s),
                    "train_y_sd": train_sd, "common_training_y_sd": float(common_sd[j]),
                    "lower95": float(mu - Z95 * s), "upper95": float(mu + Z95 * s)}
                   for idx, y, mu, s in zip(te, truth, pred, sd)]
    return metrics, kernels, warning_rows, predictions


def stress(jobs):
    parameters, outputs, X, Y = read_data()
    case_ids = np.arange(len(X))
    random_tr, random_te = train_test_split(case_ids, test_size=82, random_state=42, shuffle=True)
    random_tr, random_te = np.sort(random_tr), np.sort(random_te)
    # Deliberate design-based split uses X only. It is not a physiological/clinical validity boundary.
    x_min, x_max = X.min(axis=0), X.max(axis=0)
    u = (X - x_min) / (x_max - x_min)
    radius = np.sqrt(np.mean((2 * u - 1) ** 2, axis=1))
    radial_te = np.argsort(radius, kind="stable")[-82:]
    radial_te = np.sort(radial_te)
    radial_tr = np.setdiff1d(case_ids, radial_te)
    common_tr = np.intersect1d(random_tr, radial_tr)
    common_sd = Y[common_tr].std(axis=0, ddof=0)
    assert len(random_te) == len(radial_te) == 82 and len(random_tr) == len(radial_tr) == 325
    assert not set(common_tr) & (set(random_te) | set(radial_te))
    assert np.all(common_sd > 0)
    pd.DataFrame({"output": list(outputs.columns), "common_training_y_sd": common_sd,
                  "reference_n": len(common_tr)}).to_csv(HERE / "stress_common_training_reference.csv", index=False)
    membership = pd.DataFrame({"case_id": case_ids, "empirical_radial_design_score": radius,
                               "random_test": np.isin(case_ids, random_te), "radial_test": np.isin(case_ids, radial_te),
                               "common_training_reference": np.isin(case_ids, common_tr)})
    membership.to_csv(HERE / "stress_split_membership.csv", index=False)
    pd.DataFrame({"input": list(parameters.columns), "full_design_input_min": x_min,
                  "full_design_input_max": x_max}).to_csv(HERE / "stress_design_score_coordinates.csv", index=False)
    scalers = []
    for scenario, tr in [("random_seed42", random_tr), ("radial_design", radial_tr)]:
        scaler = StandardScaler().fit(X[tr])
        for name, mean, scale in zip(parameters.columns, scaler.mean_, scaler.scale_):
            scalers.append({"scenario": scenario, "input": name, "training_mean": mean, "training_sd": scale})
    pd.DataFrame(scalers).to_csv(HERE / "stress_input_scalers.csv", index=False)
    tasks = [(scenario, j, name, X, Y, tr, te, common_sd)
             for scenario, tr, te in [("random_seed42", random_tr, random_te), ("radial_design", radial_tr, radial_te)]
             for j, name in enumerate(outputs.columns)]
    with parallel_backend("loky", inner_max_num_threads=1):
        records = Parallel(n_jobs=jobs, verbose=10)(delayed(stress_fit)(*task) for task in tasks)
    metrics = pd.DataFrame([item[0] for item in records])
    pd.DataFrame([item[1] for item in records]).to_csv(HERE / "stress_gp_kernels.csv", index=False)
    pd.DataFrame([row for item in records for row in item[2]], columns=["scenario", "output", "category", "message"]).to_csv(HERE / "stress_warnings.csv", index=False)
    predictions = pd.DataFrame([row for item in records for row in item[3]])
    predictions.to_csv(HERE / "stress_predictions.csv", index=False)
    metrics.to_csv(HERE / "stress_metrics_by_output.csv", index=False)
    aggregate = metrics.groupby("scenario", sort=False).agg(
        n_outputs=("output", "size"), mean_r2=("r2", "mean"),
        mean_coverage95=("coverage95", "mean"),
        mean_nrmse_common_training_sd=("rmse_over_common_training_sd", "mean"),
        mean_nmae_common_training_sd=("mae_over_common_training_sd", "mean"),
        mean_dimensionless_width95_common_training_sd=("mean_width95_over_common_training_sd", "mean"),
        mean_nrmse_own_training_sd=("rmse_over_train_sd", "mean"),
        mean_dimensionless_width95_own_training_sd=("mean_width95_over_train_sd", "mean"),
    ).reset_index()
    aggregate.to_csv(HERE / "stress_summary_dimensionless.csv", index=False)

    # Regression test: change measurement units independently for every input and output.
    input_factors = np.logspace(-3, 3, X.shape[1])
    scaled_sc = StandardScaler().fit(X[random_tr] * input_factors)
    base_sc = StandardScaler().fit(X[random_tr])
    scaled_z = scaled_sc.transform(X[random_te] * input_factors)
    base_z = base_sc.transform(X[random_te])
    input_z_error = float(np.max(np.abs(scaled_z - base_z)))
    assert input_z_error < 1e-10
    output_factors = dict(zip(outputs.columns, np.logspace(-3, 3, Y.shape[1])))
    invariance_errors = []
    for (scenario, name), group in predictions.groupby(["scenario", "output"], sort=False):
        factor = output_factors[name]
        old = metric_record(group.y_true.to_numpy(), group.y_pred.to_numpy(), group.y_std.to_numpy(),
                            group.train_y_sd.iloc[0], group.common_training_y_sd.iloc[0])
        new = metric_record(group.y_true.to_numpy() * factor, group.y_pred.to_numpy() * factor,
                            group.y_std.to_numpy() * factor, group.train_y_sd.iloc[0] * factor,
                            group.common_training_y_sd.iloc[0] * factor)
        for key in old:
            if key.startswith(("rmse_over", "mae_over", "mean_width95_over")) or key in ("r2", "coverage95"):
                invariance_errors.append(abs(new[key] - old[key]))
    assert max(invariance_errors) < 1e-10
    # One additional GP refit under a changed output unit checks the normalize_y training path too.
    edv = list(outputs.columns).index("EDV,lv")
    reference = predictions[predictions.scenario.eq("random_seed42") & predictions.output.eq("EDV,lv")].sort_values("case_id")
    gp_scaled = make_gp()
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as scale_warnings:
        warnings.simplefilter("always")
        gp_scaled.fit(base_sc.transform(X[random_tr]), Y[random_tr, edv] * 1000)
        mu_scaled, sd_scaled = gp_scaled.predict(base_z, return_std=True)
    prediction_difference = float(np.max(np.abs(mu_scaled / 1000 - reference.y_pred.to_numpy())) / Y[random_tr, edv].std(ddof=0))
    sd_difference = float(np.max(np.abs(sd_scaled / 1000 - reference.y_std.to_numpy())) / Y[random_tr, edv].std(ddof=0))
    assert prediction_difference < 1e-5 and sd_difference < 1e-5
    save_json(HERE / "unit_rescaling_checks.json", {
        "status": "PASS", "input_scale_factors": input_factors.tolist(),
        "input_standardized_coordinate_max_abs_error": input_z_error,
        "output_scale_factors": output_factors,
        "dimensionless_metric_max_abs_error": max(invariance_errors),
        "refitted_edv_output_factor": 1000,
        "refitted_edv_prediction_max_difference_over_training_sd": prediction_difference,
        "refitted_edv_predictive_sd_max_difference_over_training_sd": sd_difference,
        "refitted_edv_scaled_kernel": str(gp_scaled.kernel_),
        "refitted_edv_scaled_warnings": [str(item.message) for item in scale_warnings],
    })
    save_json(HERE / "stress_settings.json", {
        "status": "COMPLETE", "random_split_seed": 42, "test_n_each": 82, "train_n_each": 325,
        "radial_test_definition": "Top82 RMS radii after empirical full-design X minmax scaling; stable case-order tie handling.",
        "design_split_uses_target_values": False,
        "common_reference_definition": "Population output SD across intersection of BOTH scenario training sets; no target from either test cohort.",
        "common_reference_n": len(common_tr), "common_reference_case_ids": common_tr.tolist(),
        "random_training_case_ids": random_tr.tolist(), "radial_training_case_ids": radial_tr.tolist(),
        "shared_test_cases": len(np.intersect1d(random_te, radial_te)),
        "gp": "Constant*isotropicMatern(nu2.5)+WhiteKernel; normalize_y=True; initial+3restarts; optimizerseed0",
        "jobs": jobs, "fit_count": 40, "extra_unit_invariance_refits": 1,
        "limitations": "One prespecified random cohort and one design-based radial cohort; not clinicalOOD, not causal governance-effectiveness evaluation; cohorts differ.",
    })
    print(aggregate.to_string(index=False), flush=True)


def oof_diagnostics():
    _, outputs, X, Y = read_data()
    predictions = pd.read_csv(OOF)
    required = ["repeat", "seed", "fold", "case_id", "output", "y_true", "y_pred", "y_std", "train_y_sd"]
    assert set(required).issubset(predictions.columns)
    assert len(predictions) == 3 * 407 * 20
    assert not predictions.duplicated(["repeat", "case_id", "output"]).any()
    names = list(outputs.columns)
    case_rows, output_rows, threshold_rows = [], [], []
    for repeat, seed in enumerate(SEEDS):
        for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(X)):
            group = predictions[predictions["repeat"].eq(repeat) & predictions.fold.eq(fold)]
            assert set(group.seed) == {seed} and set(group.case_id) == set(te)
            scaler = StandardScaler().fit(X[tr])
            ztr, zte = scaler.transform(X[tr]), scaler.transform(X[te])
            neighbor = NearestNeighbors(n_neighbors=2).fit(ztr)
            train_distances = neighbor.kneighbors(ztr)[0][:, 1]
            q80, q95 = np.quantile(train_distances, [.8, .95])
            test_distances = neighbor.kneighbors(zte, n_neighbors=1)[0][:, 0]
            threshold_rows.append({"repeat": repeat, "seed": seed, "fold": fold, "train_n": len(tr),
                                   "test_n": len(te), "train_nn_q80": q80, "train_nn_q95": q95})
            output_sd = Y[tr].std(axis=0, ddof=0)
            for local, case_id in enumerate(te):
                g = group[group.case_id.eq(case_id)].set_index("output").loc[names]
                np.testing.assert_allclose(g.y_true, Y[case_id], rtol=0, atol=1e-12)
                np.testing.assert_allclose(g.train_y_sd, output_sd, rtol=1e-12, atol=1e-12)
                distance = float(test_distances[local])
                status = "supported" if distance <= q80 else "near-boundary" if distance <= q95 else "outside-local-support"
                error = g.y_pred.to_numpy() - g.y_true.to_numpy()
                sd = g.y_std.to_numpy()
                coverage = np.abs(error) <= Z95 * sd
                edv = names.index("EDV,lv")
                case_rows.append({
                    "repeat": repeat, "seed": seed, "fold": fold, "case_id": int(case_id),
                    "nn_distance": distance, "train_nn_q80": q80, "train_nn_q95": q95,
                    "nn_distance_over_q95": distance / q95, "support_status": status,
                    "mean_abs_error_over_train_sd_20": float(np.mean(np.abs(error) / output_sd)),
                    "mean_width95_over_train_sd_20": float(np.mean(2 * Z95 * sd / output_sd)),
                    "coverage_fraction20": float(coverage.mean()),
                    "edv_abs_error_physical": float(abs(error[edv])),
                    "edv_predictive_sd_physical": float(sd[edv]),
                })
                for j, name in enumerate(names):
                    output_rows.append({
                        "repeat": repeat, "seed": seed, "fold": fold, "case_id": int(case_id), "output": name,
                        "support_status": status, "y_true": float(g.y_true.iloc[j]), "y_pred": float(g.y_pred.iloc[j]),
                        "y_std": float(sd[j]), "train_y_sd": float(output_sd[j]),
                        "abs_error_physical": float(abs(error[j])), "width95_physical": float(2 * Z95 * sd[j]),
                        "abs_error_over_train_sd": float(abs(error[j]) / output_sd[j]),
                        "width95_over_train_sd": float(2 * Z95 * sd[j] / output_sd[j]), "covered95": bool(coverage[j]),
                    })
    cases = pd.DataFrame(case_rows).sort_values(["repeat", "case_id"])
    detailed = pd.DataFrame(output_rows).sort_values(["repeat", "case_id", "output"])
    cases.to_csv(HERE / "domain_case_records_by_repeat.csv", index=False)
    detailed.to_csv(HERE / "domain_output_records_physical_and_dimensionless.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(HERE / "domain_training_thresholds.csv", index=False)
    for keys, name in [(["repeat", "seed", "support_status"], "domain_status_by_repeat.csv"),
                       (["repeat", "seed", "fold", "support_status"], "domain_status_by_fold.csv")]:
        summary = cases.groupby(keys).agg(
            unique_cases=("case_id", "nunique"), mean_nn_distance=("nn_distance", "mean"),
            mean_normalized_abs_error20=("mean_abs_error_over_train_sd_20", "mean"),
            mean_dimensionless_width95_20=("mean_width95_over_train_sd_20", "mean"),
            mean_coverage_fraction20=("coverage_fraction20", "mean"),
        ).reset_index()
        summary.to_csv(HERE / name, index=False)
    metrics = []
    for (repeat, seed, output), group in detailed.groupby(["repeat", "seed", "output"]):
        e = group.y_pred - group.y_true
        metrics.append({"repeat": repeat, "seed": seed, "output": output, "unique_cases": group.case_id.nunique(),
                        "physical_rmse": float(np.sqrt(np.mean(e ** 2))), "physical_mae": float(np.abs(e).mean()),
                        "physical_mean_width95": float(group.width95_physical.mean()),
                        "mean_normalized_abs_error": float(group.abs_error_over_train_sd.mean()),
                        "mean_dimensionless_width95": float(group.width95_over_train_sd.mean()),
                        "coverage95": float(group.covered95.mean())})
    pd.DataFrame(metrics).to_csv(HERE / "domain_output_metrics_by_repeat.csv", index=False)
    correlations = []
    pairs = [("nn_distance", "mean_abs_error_over_train_sd_20"),
             ("nn_distance", "mean_width95_over_train_sd_20"),
             ("nn_distance_over_q95", "mean_abs_error_over_train_sd_20"),
             ("nn_distance_over_q95", "mean_width95_over_train_sd_20"),
             ("nn_distance", "edv_abs_error_physical"), ("nn_distance", "edv_predictive_sd_physical")]
    for level, keys in [("repeat", ["repeat", "seed"]), ("fold", ["repeat", "seed", "fold"])]:
        for identifiers, group in cases.groupby(keys):
            values = dict(zip(keys, identifiers))
            for x, y in pairs:
                correlations.append({"level": level, **values, "x": x, "y": y,
                                     "unique_cases": group.case_id.nunique(),
                                     "spearman_rho_descriptive": float(spearmanr(group[x], group[y]).statistic)})
    correlation_table = pd.DataFrame(correlations)
    correlation_table.to_csv(HERE / "domain_correlations_by_repeat_and_fold.csv", index=False)
    repeat_correlations = correlation_table[correlation_table.level.eq("repeat")]
    repeat_correlations.groupby(["x", "y"]).agg(
        mean_rho=("spearman_rho_descriptive", "mean"), sd_across_three_partitions=("spearman_rho_descriptive", "std"),
        minimum_rho=("spearman_rho_descriptive", "min"), maximum_rho=("spearman_rho_descriptive", "max"),
    ).reset_index().to_csv(HERE / "domain_correlation_partition_variation.csv", index=False)
    save_json(HERE / "oof_settings.json", {
        "status": "COMPLETE", "oof_path_relative_to_results": str(OOF.relative_to(RESULTS)),
        "oof_sha256": digest(OOF), "seeds": SEEDS, "folds_per_repeat": 5,
        "unique_source_cases": 407, "repeat_case_records": len(cases), "repeat_case_output_records": len(detailed),
        "support_definition": "Per-fold training standardized Euclidean NN distance; thresholds train self-excluded NN80th/95th percentiles.",
        "normalization": "Each heldout physical error/width divided by that fold's population training output SD before aggregation.",
        "statistical_interpretation": "All correlations descriptive by repeat/fold. No pooled1221-case p-values or independent-case confidence intervals. Across-repeat SD is partition variation only.",
    })
    print(pd.read_csv(HERE / "domain_status_by_repeat.csv").to_string(index=False), flush=True)
    print(repeat_correlations.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["stress", "oof", "all"], required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    started = datetime.now(timezone.utc).isoformat()
    exit_code, error = 0, None
    try:
        HERE.mkdir(parents=True, exist_ok=True)
        save_json(HERE / "environment.json", {
            "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
            "parameters_sha256": digest(DATA / "parameters.csv"), "outputs_sha256": digest(DATA / "outputs.csv"),
            "computational_threads_per_worker": 1,
        })
        if args.mode in ("stress", "all"):
            stress(args.jobs)
        if args.mode in ("oof", "all"):
            oof_diagnostics()
    except BaseException:
        exit_code, error = 1, traceback.format_exc()
        raise
    finally:
        record = {"started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
                  "command": [sys.executable, *sys.argv], "exit_code": exit_code, "error": error}
        with (HERE / "command_exits.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
