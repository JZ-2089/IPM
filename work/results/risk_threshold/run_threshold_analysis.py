"""Posterior simulation-parameter exceedance from the audited 82-case inverse analysis."""

import hashlib
import json
from pathlib import Path
import platform
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import beta, rankdata
import scipy
import sklearn
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent
SOURCE = RESULTS / "reviewer_inverse"
DATA = RESULTS / "_runtime" / "data" / "fourchamber"
THRESHOLDS = (0.8, 1.0, 1.2)
MODELS = ("Full-45 isotropic", "Screened-8 ARD")
GRIDS = ("Training range", "Training 1st–99th")
SCHEDULES = {"EDV SD": (0, .02, .05, .10, .25, .50),
             "Emulator SD": (.5, 1, 2)}
BIN_EDGES = np.linspace(0, 1, 6)
BOOTSTRAPS = 5000
BOOTSTRAP_SEED = 83175
EPS = 1e-15
SCORES = ("brier", "log_loss", "roc_auc", "accuracy", "balanced_accuracy",
          "sensitivity", "specificity", "precision", "f1", "ece")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def interval(count, total):
    if total == 0:
        return np.nan, np.nan
    lo = 0.0 if count == 0 else beta.ppf(.025, count, total - count + 1)
    hi = 1.0 if count == total else beta.ppf(.975, count + 1, total - count)
    return float(lo), float(hi)


def ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan, dtype=float),
                     where=denominator != 0)


def metric_arrays(y, probability):
    y, p = np.broadcast_arrays(y, probability)
    positives = y.sum(axis=-1)
    negatives = y.shape[-1] - positives
    rank = rankdata(p, axis=-1)
    auc = ratio((rank * y).sum(axis=-1) - positives * (positives + 1) / 2,
                positives * negatives)
    label = p >= .5
    tp, tn = ((label & y).sum(axis=-1), ((~label) & (~y)).sum(axis=-1))
    fp, fn = ((label & (~y)).sum(axis=-1), ((~label) & y).sum(axis=-1))
    sensitivity, specificity = ratio(tp, positives), ratio(tn, negatives)
    clipped = np.clip(p, EPS, 1 - EPS)
    ece = np.zeros(p.shape[:-1])
    for lower, upper in zip(BIN_EDGES[:-1], BIN_EDGES[1:], strict=True):
        selected = (p >= lower) & ((p < upper) if upper < 1 else (p <= upper))
        ece += np.abs(np.where(selected, p - y, 0).sum(axis=-1)) / p.shape[-1]
    return dict(
        brier=np.mean((p - y)**2, axis=-1),
        log_loss=-np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped), axis=-1),
        roc_auc=auc, accuracy=(tp + tn) / y.shape[-1],
        balanced_accuracy=(sensitivity + specificity) / 2,
        sensitivity=sensitivity, specificity=specificity, precision=ratio(tp, tp + fp),
        f1=ratio(2 * tp, 2 * tp + fp + fn), ece=ece, tp=tp, tn=tn, fp=fp, fn=fn,
    )


def primary_bootstrap(y, probability, indices):
    results = metric_arrays(y[indices], probability[indices])
    return {f"{score}_{bound}": finite_quantile(results[score], level)
            for score in SCORES for bound, level in (("case_boot95_low", .025),
                                                     ("case_boot95_high", .975))}


def finite_quantile(values, level):
    finite = np.asarray(values)[np.isfinite(values)]
    return np.quantile(finite, level) if len(finite) else np.nan


def reliability_rows(key, y, probability):
    output = []
    for j, (lower, upper) in enumerate(zip(BIN_EDGES[:-1], BIN_EDGES[1:], strict=True)):
        selected = (probability >= lower) & ((probability < upper) if upper < 1 else
                                            (probability <= upper))
        count = int(selected.sum())
        events = int(y[selected].sum())
        low, high = interval(events, count)
        output.append(dict(**key, bin=j, bin_lower=lower, bin_upper=upper, n=count,
                           event_count=events,
                           mean_probability=probability[selected].mean() if count else np.nan,
                           observed_fraction=events / count if count else np.nan,
                           fraction_CP95_low=low, fraction_CP95_high=high))
    return output


def kernel_from_metadata(record):
    hypers = record["kernel"]
    length = np.array(hypers["ls"])
    if len(length) == 1:
        length = float(length[0])
    return ConstantKernel(hypers["const"]) * Matern(length_scale=length, nu=2.5) + WhiteKernel(
        hypers["noise"])


def fixed_model(record, parameters, inputs, response, train, scaler):
    columns = record["retained_inputs"]
    indices = [list(parameters.columns).index(name) for name in columns]
    fitted = GaussianProcessRegressor(kernel=kernel_from_metadata(record), normalize_y=True,
                                     optimizer=None, alpha=1e-10).fit(
        scaler.transform(inputs[train])[:, indices], response[train])
    return fitted, indices


def grid_prediction(gp, indices, query, parameter, grid_z):
    all_means, all_sds = [], []
    for start in range(0, len(query), 8):
        batch = np.repeat(query[start:start + 8, None, indices], len(grid_z), axis=1)
        batch[:, :, indices.index(parameter)] = grid_z
        mean, sd = gp.predict(batch.reshape(-1, len(indices)), return_std=True)
        all_means.append(mean.reshape(batch.shape[:2]))
        all_sds.append(sd.reshape(batch.shape[:2]))
    return np.vstack(all_means), np.vstack(all_sds)


def posterior_mass(mean, sd, observed, noise_sd):
    variance = sd**2 + noise_sd**2
    log_likelihood = -.5 * ((observed[:, :, None] - mean)**2 / variance + np.log(variance))
    mass = np.exp(log_likelihood - logsumexp(log_likelihood, axis=-1, keepdims=True))
    np.testing.assert_allclose(mass.sum(axis=-1), 1, atol=1e-13)
    return mass


def summarize_condition(key, y, probability, baseline_brier):
    values = metric_arrays(y, probability)
    draw_rows = []
    for draw in range(len(probability)):
        row = dict(**key, draw=draw, n_cases=len(y), events=int(y.sum()),
                   **{score: vector[draw] for score, vector in values.items()})
        row["brier_skill_vs_grid_prior"] = 1 - row["brier"] / baseline_brier
        draw_rows.append(row)
    row = dict(**key, n_cases=len(y), events=int(y.sum()), prevalence=float(y.mean()),
               noise_draws=len(probability))
    for name in (*SCORES, "brier_skill_vs_grid_prior"):
        vector = np.array([r[name] for r in draw_rows])
        row[f"{name}_mean"] = np.mean(vector[np.isfinite(vector)]) if np.isfinite(vector).any() else np.nan
        row[f"{name}_noise_p05"] = finite_quantile(vector, .05)
        row[f"{name}_noise_p95"] = finite_quantile(vector, .95)
    return row, draw_rows


def figure(rows, probabilities, primary_reliability, out):
    fig, axes = plt.subplots(2, 2, figsize=(9.1, 7.0), layout="constrained")
    fig.suptitle("Synthetic exceedance aᵥ > 1.0 · training-range prior", fontsize=12)
    colors = dict(zip(MODELS, ("#12625d", "#984016"), strict=True))
    table = pd.DataFrame(rows)
    primary = table[(table.grid == GRIDS[0]) & (table.noise_scale == "EDV SD") &
                    (table.threshold == 1.0)]
    y = probabilities["event_1"]
    for model in MODELS:
        key = "m0" if model == MODELS[0] else "m1"
        p = probabilities[f"{key}_g0_edv_0"][0, :, 1]
        fpr, tpr, _ = roc_curve(y, p)
        auc = float(primary[(primary.emulator == model) & (primary.noise_ratio == 0)].roc_auc_mean.iloc[0])
        axes[0, 0].plot(fpr, tpr, label=f"{model} (AUC {auc:.3f})", c=colors[model])
        reliable = [r for r in primary_reliability if r["emulator"] == model and
                    r["grid"] == GRIDS[0] and r["threshold"] == 1.0 and r["n"]]
        x = [r["mean_probability"] for r in reliable]
        z = [r["observed_fraction"] for r in reliable]
        low = [a - r["fraction_CP95_low"] for a, r in zip(z, reliable, strict=True)]
        high = [r["fraction_CP95_high"] - a for a, r in zip(z, reliable, strict=True)]
        axes[0, 1].errorbar(x, z, yerr=[low, high], fmt="o-", capsize=3, lw=1.5,
                          label=model, c=colors[model])
        subset = primary[primary.emulator == model].sort_values("noise_ratio")
        for ax, score in zip(axes[1], ("brier", "roc_auc"), strict=True):
            x = subset.noise_ratio.to_numpy() * 100
            ax.plot(x, subset[f"{score}_mean"], "o-", color=colors[model], label=model)
            ax.fill_between(x, subset[f"{score}_noise_p05"], subset[f"{score}_noise_p95"],
                            color=colors[model], alpha=.13)
    axes[0, 0].plot([0, 1], [0, 1], ":", c="0.5", lw=1)
    axes[0, 0].set(title="a  Zero added noise", xlabel="False-positive rate",
                   ylabel="True-positive rate", xlim=(0, 1), ylim=(0, 1))
    axes[0, 0].legend(loc="lower right", fontsize=8, frameon=False)
    axes[0, 1].plot([0, 1], [0, 1], ":", c="0.5", lw=1)
    axes[0, 1].set(title="b  Reliability (82 cases)", xlabel="Mean predicted exceedance probability",
                   ylabel="Observed exceedance fraction", xlim=(0, 1), ylim=(-.02, 1.02))
    axes[1, 0].axhline(primary.grid_prior_brier.iloc[0], ls=":", c="0.4", lw=1,
                       label="Uniform grid prior")
    axes[1, 0].set(title="c  Probability error", xlabel="Added EDV noise SD (% of training SD)",
                   ylabel="Brier score")
    axes[1, 1].axhline(.5, ls=":", c="0.4", lw=1)
    axes[1, 1].set(title="d  Ranking", xlabel="Added EDV noise SD (% of training SD)",
                   ylabel="ROC-AUC")
    for ax in axes.ravel():
        ax.grid(color="0.91", lw=.6)
    fig.savefig(out / "threshold_exceedance.png", dpi=300, facecolor="white")
    fig.savefig(out / "threshold_exceedance.pdf", facecolor="white")
    plt.close(fig)


def main():
    start = time.perf_counter()
    metadata = json.loads((SOURCE / "inverse_robustness_metadata.json").read_text(encoding="utf-8"))
    parameters = pd.read_csv(DATA / "parameters.csv")
    output = pd.read_csv(DATA / "outputs.csv")
    X = parameters.to_numpy(dtype=float)
    y = output["EDV,lv"].to_numpy(dtype=float)
    train, test = np.array(metadata["train_ids"]), np.array(metadata["holdout_ids"])
    assert X.shape == (407, 45) and len(train) == 325 and len(test) == 82
    assert set(train).isdisjoint(test) and set(np.r_[train, test]) == set(range(407))
    assert np.isfinite(X).all() and np.isfinite(y).all()
    for name, expected in metadata["input_sha256"].items():
        assert sha256(DATA / name) == expected
    assert metadata["n_grid"] == 400
    scaler = StandardScaler().fit(X[train])
    z = scaler.transform(X)
    variable = list(parameters.columns).index("a,v")
    truth = X[test, variable]
    for thresholds in THRESHOLDS:
        assert X[train, variable].min() < thresholds < X[train, variable].max()
    event = np.column_stack([truth > threshold for threshold in THRESHOLDS])
    noise = np.random.default_rng(metadata["noise_seed"]).standard_normal((metadata["n_draws"], len(test)))
    resamples = np.random.default_rng(BOOTSTRAP_SEED).integers(0, 82, size=(BOOTSTRAPS, 82))
    arrays = dict(case_id=test, truth=truth, edv_observation=y[test], noise_standard_normal=noise,
                  thresholds=np.array(THRESHOLDS),
                  **{f"event_{t:g}": event[:, j] for j, t in enumerate(THRESHOLDS)})
    original_cases = pd.read_csv(SOURCE / "inverse_robustness_by_case.csv")
    original_draws = pd.read_csv(SOURCE / "inverse_robustness_by_draw.csv")
    summary, draw_records, case_records, baseline_records = [], [], [], []
    reliable, bootstrap_rows, paired_rows, reconciliation, resolution = [], [], [], [], []
    gp_details = {}
    with threadpool_limits(limits=1):
        for mi, model in enumerate(MODELS):
            details = metadata["model_details"][model]
            gp, indices = fixed_model(details, parameters, X, y, train, scaler)
            gp_details[model] = dict(kernel=str(gp.kernel_), retained_inputs=details["retained_inputs"])
            for gi, grid_name in enumerate(GRIDS):
                lower, upper = metadata["prior_bounds"][grid_name]
                assert lower < min(THRESHOLDS) < max(THRESHOLDS) < upper
                grid = np.linspace(lower, upper, metadata["n_grid"])
                standardized = (grid - scaler.mean_[variable]) / scaler.scale_[variable]
                mean, sd = grid_prediction(gp, indices, z[test], variable, standardized)
                arrays[f"m{mi}_g{gi}_grid"] = grid
                arrays[f"m{mi}_g{gi}_predictive_mean"] = mean
                arrays[f"m{mi}_g{gi}_predictive_sd"] = sd
                prior_probability = (grid[:, None] > THRESHOLDS).mean(axis=0)
                train_probability = (X[train, variable, None] > THRESHOLDS).mean(axis=0)
                prior_brier = np.mean((prior_probability - event)**2, axis=0)
                for ti, threshold in enumerate(THRESHOLDS):
                    for baseline, rate in (("Uniform grid prior", prior_probability[ti]),
                                            ("Training prevalence", train_probability[ti])):
                        values = metric_arrays(event[:, ti], np.full((1, 82), rate))
                        key = dict(grid=grid_name, threshold=threshold, baseline=baseline)
                        record = dict(**key, probability=rate, n_cases=82, events=int(event[:, ti].sum()),
                                      **{k: float(v[0]) for k, v in values.items()})
                        bootstrap = primary_bootstrap(event[:, ti], np.full(82, rate), resamples)
                        baseline_records.append({**record, **bootstrap})
                for scale, ratios in SCHEDULES.items():
                    for ratio_ in ratios:
                        sigma = ratio_ * (metadata["training_edv_sd_mL"] if scale == "EDV SD"
                                          else details["training_loo_sd_mL"])
                        observation = y[test][None] + sigma * noise if ratio_ else y[test][None]
                        mass = posterior_mass(mean, sd, observation, sigma)
                        probability = mass @ (grid[:, None] > THRESHOLDS).astype(float)
                        identifier = f"m{mi}_g{gi}_{'edv' if scale == 'EDV SD' else 'emu'}_{ratio_:g}"
                        arrays[identifier] = probability
                        if ratio_ == 0:
                            arrays[f"m{mi}_g{gi}_zero_mass"] = mass[0]
                        posterior_mean = mass @ grid
                        original = original_cases[(original_cases.emulator == model) &
                                                  (original_cases.grid == grid_name) &
                                                  (original_cases.noise_scale == scale) &
                                                  (original_cases.noise_ratio == ratio_)].set_index("case").loc[test]
                        max_mean_error = float(np.max(np.abs(posterior_mean.mean(axis=0) -
                                                            original.posterior_mean.to_numpy())))
                        assert max_mean_error < 1e-11, max_mean_error
                        prior_draw = original_draws[(original_draws.emulator == model) &
                                                   (original_draws.grid == grid_name) &
                                                   (original_draws.noise_scale == scale) &
                                                   (original_draws.noise_ratio == ratio_)].sort_values("draw")
                        mae = np.mean(np.abs(posterior_mean - truth), axis=1)
                        max_mae_error = float(np.max(np.abs(mae - prior_draw.mae.to_numpy())))
                        assert max_mae_error < 1e-11, max_mae_error
                        reconciliation.append(dict(emulator=model, grid=grid_name, noise_scale=scale,
                                                   noise_ratio=ratio_, n_cases=82, n_draws=len(mass),
                                                   max_case_posterior_mean_abs_error=max_mean_error,
                                                   max_draw_MAE_abs_error=max_mae_error))
                        for ti, threshold in enumerate(THRESHOLDS):
                            key = dict(emulator=model, grid=grid_name, threshold=threshold,
                                       noise_scale=scale, noise_ratio=ratio_, noise_sd_mL=sigma)
                            result, rows = summarize_condition(key, event[:, ti], probability[:, :, ti],
                                                               prior_brier[ti])
                            result["grid_prior_probability"] = prior_probability[ti]
                            result["grid_prior_brier"] = prior_brier[ti]
                            summary.append(result)
                            draw_records.extend(rows)
                            for i, case in enumerate(test):
                                case_records.append(dict(**key, case=int(case), truth=truth[i],
                                                         event=int(event[i, ti]),
                                                         probability_mean=probability[:, i, ti].mean(),
                                                         probability_noise_p05=np.quantile(probability[:, i, ti], .05),
                                                         probability_noise_p95=np.quantile(probability[:, i, ti], .95)))
                            if ratio_ == 0:
                                reliable.extend(reliability_rows(key, event[:, ti], probability[0, :, ti]))
                                estimate = metric_arrays(event[:, ti], probability[0, :, ti])
                                bounds = primary_bootstrap(event[:, ti], probability[0, :, ti], resamples)
                                bootstrap_rows.append(dict(**key, n_cases=82, events=int(event[:, ti].sum()),
                                                           **{k: float(v) for k, v in estimate.items()}, **bounds))
                            print(f"{model}, {grid_name}, {scale} {ratio_:g}, t={threshold:g}: "
                                  f"Brier={result['brier_mean']:.5f}, AUC={result['roc_auc_mean']:.4f}", flush=True)
                # Grid resolution diagnostic at zero noise. These posterior predictions
                # use the fitted GP and the same prior support.
                for count in (800, 1600):
                    dense_grid = np.linspace(lower, upper, count)
                    dense_z = (dense_grid - scaler.mean_[variable]) / scaler.scale_[variable]
                    dense_mean, dense_sd = grid_prediction(gp, indices, z[test], variable, dense_z)
                    dense_mass = posterior_mass(dense_mean, dense_sd, y[test][None], 0)
                    dense_p = (dense_mass @ (dense_grid[:, None] > THRESHOLDS).astype(float))[0]
                    base = arrays[f"m{mi}_g{gi}_edv_0"][0]
                    for ti, threshold in enumerate(THRESHOLDS):
                        resolution.append(dict(emulator=model, grid=grid_name, threshold=threshold,
                                               grid_points=count, max_abs_probability_change=float(
                                                   np.max(np.abs(dense_p[:, ti] - base[:, ti]))),
                                               mean_abs_probability_change=float(
                                                   np.mean(np.abs(dense_p[:, ti] - base[:, ti]))),
                                               brier=float(metric_arrays(event[:, ti], dense_p[:, ti])["brier"])))
                        arrays[f"m{mi}_g{gi}_dense{count}_p"] = dense_p
    # Paired bootstrap of the two fitted configurations, with the holdout as
    # resampling unit and identical row resamples for every comparator.
    for gi, grid_name in enumerate(GRIDS):
        for ti, threshold in enumerate(THRESHOLDS):
            p0, p1 = [arrays[f"m{mi}_g{gi}_edv_0"][0, :, ti] for mi in (0, 1)]
            r0 = metric_arrays(event[:, ti][resamples], p0[resamples])
            r1 = metric_arrays(event[:, ti][resamples], p1[resamples])
            for score in SCORES:
                delta = r0[score] - r1[score]
                point = float(metric_arrays(event[:, ti], p0)[score] -
                              metric_arrays(event[:, ti], p1)[score])
                paired_rows.append(dict(grid=grid_name, threshold=threshold, comparison="Full minus screened",
                                        metric=score, mean_difference=point,
                                        case_boot95_low=finite_quantile(delta, .025),
                                        case_boot95_high=finite_quantile(delta, .975)))
    # Baselines are independent of emulator configuration.
    baseline_table = pd.DataFrame(baseline_records).drop_duplicates()
    baseline_table.to_csv(OUT / "baseline_metrics.csv", index=False)
    for name, records in (("condition_summary", summary), ("metrics_by_draw", draw_records),
                          ("probabilities_by_case", case_records), ("reliability_zero_noise", reliable),
                          ("zero_noise_case_bootstrap", bootstrap_rows),
                          ("paired_zero_noise_bootstrap", paired_rows),
                          ("posterior_reconciliation", reconciliation),
                          ("grid_resolution", resolution)):
        pd.DataFrame(records).to_csv(OUT / f"{name}.csv", index=False)
    np.savez_compressed(OUT / "posterior_probabilities.npz", **arrays)
    figure(summary, arrays, reliable, OUT)
    configuration = dict(
        objective="P(a_v > threshold | EDV, known non-target simulation inputs), synthetic parameter exceedance",
        primary=dict(grid=GRIDS[0], threshold=1.0, noise_scale="EDV SD", noise_ratio=0),
        threshold_rationale="Fixed values 0.8, 1.0, 1.2 within the approximately 0.5–1.5 training design range; 1.0 is the rounded design midpoint, without clinical meaning",
        thresholds=THRESHOLDS, classification_probability_cutoff=.5,
        bootstrap=dict(replicates=BOOTSTRAPS, seed=BOOTSTRAP_SEED, unit="held-out case",
                       interval="percentile 95%; conditional on fixed training fit and fixed thresholds"),
        reliability_bin_edges=BIN_EDGES.tolist(), probability_clip_for_log_loss=EPS,
        posterior="Uniform discrete 400-point grid prior, sum of normalized masses strictly above threshold",
        uncertainty="Case bootstrap for zero added noise; 5th–95th percentile across 64 paired noise draws for positive noise, always the same 82 held-out cases",
        gp_handling="Reconstruct fitted posterior with saved kernel hyperparameters, normalization and alpha=1e-10, optimizer disabled",
        source_metadata_sha256=sha256(SOURCE / "inverse_robustness_metadata.json"),
        source_case_results_sha256=sha256(SOURCE / "inverse_robustness_by_case.csv"),
        input_sha256=metadata["input_sha256"], train_ids=train.tolist(), holdout_ids=test.tolist(),
        models=gp_details, prior_bounds=metadata["prior_bounds"], split_seed=metadata["split_seed"],
        noise_seed=metadata["noise_seed"], noise_draws=metadata["n_draws"],
        true_event_counts={f"{threshold:g}": int(event[:, i].sum()) for i, threshold in enumerate(THRESHOLDS)},
        training_event_counts={f"{threshold:g}": int((X[train, variable] > threshold).sum()) for threshold in THRESHOLDS},
        n_cases=82, n_train=325, primary_grid_points=400, resolution_check_points=[800, 1600],
        warnings="Metric denominators that equal zero return NaN. No probability recalibration or threshold tuning uses the test cases.",
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                      sklearn=sklearn.__version__, pandas=pd.__version__, matplotlib=matplotlib.__version__),
        wall_seconds=time.perf_counter() - start)
    (OUT / "settings.json").write_text(json.dumps(configuration, indent=2) + "\n", encoding="utf-8")
    print(f"Completed {len(summary)} conditions with 82 cases each in {configuration['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
