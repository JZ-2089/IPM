"""Corrected, nested and repeated-noise two-parameter cardiac inverse experiment.

All generated files stay beside this script. Imported sources are read only.
"""

from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import binomtest
from sklearn.covariance import LedoitWolf
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1]
DATA = RESULTS / "_runtime/data/fourchamber"
OUTPUTS = ["EDV,lv", "ESV,lv", "EDP,lv", "pMax,lv", "EDV,rv", "ESV,rv", "EDP,rv", "pMax,rv"]
STRATEGIES = ["EDV known loading", "EDV uncertain loading", "LV4 independent", "LV4 correlation-aware", "BiV8 independent", "BiV8 correlation-aware"]
NOISE = [0.0, 0.02, 0.05, 0.10, 0.25, 0.50]
SETTINGS = {
    "split_seed": 7, "n_train": 325, "n_test": 82, "noise_seed": 11,
    "nonzero_noise_draws": 64, "noise_fracs_training_population_sd": NOISE,
    "outer_optimizer_starts": 4, "inner_optimizer_starts": 4, "optimizer_random_state": 0,
    "inner_folds": 5, "inner_seed": 207,
    "kernel": "Constant(1,[1e-3,1e3])*Matern(nu=2.5,length_scale=1,[1e-2,1e5])+White(.01,[1e-8,10])",
    "alpha": 1e-10, "normalize_y": True, "known_other_inputs": 43,
    "priors": ["training_range", "training_percentile_1_99"],
    "joint_grids": [61, 121], "known_loading_grid": 801,
    "correlation": "LedoitWolf on centered, sample-SD-standardized fully nested training-only OOF residuals",
    "covariance": "D_GP R D_GP + diagonal(independent observation variance)",
    "quadrature": "Uniform continuous priors; tensor trapezoid weights, half weight at endpoints",
    "intervals": "Marginal densities integrated on unique axes; equal-tail quantiles solve piecewise-linear-density segment integrals",
    "modes": "Marginal density maxima after nuisance integration, not coordinates of joint MAP",
    "convergence_tolerances": {
        "mean_av_MAE_abs": 0.002,
        "mean_interval_width_fraction_prior_width": 0.01,
        "zero_noise_coverage_abs": 1 / 82,
        "positive_noise_mean_coverage_abs": 0.01,
        "max_case_quantile_difference": "one fine-grid step; recorded separately from aggregate criteria",
    },
    "uncertainty_summary": "Noise-draw percentiles over the same82cases; draws are not independent cases",
}


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def experiment_provenance():
    value = {
        "source_sha256": {name:file_hash(DATA/name) for name in ("parameters.csv","outputs.csv")},
        "config": SETTINGS,
        "implementation_sha256": file_hash(Path(__file__)),
        "versions": {name:importlib.metadata.version(name) for name in ("numpy","scipy","scikit-learn","pandas")},
    }
    return {"fingerprint":canonical_hash(value), **value}


def assert_fit_provenance():
    metadata = json.loads((HERE/"fit_metadata.json").read_text())
    expected = experiment_provenance()
    assert metadata.get("provenance",{}).get("fingerprint") == expected["fingerprint"], (
        "Fit provenance absent or stale: inputs, config, code or dependency versions changed. "
        "Use a fresh output directory or explicitly audited cache adoption; do not silently reuse this fit."
    )
    assert metadata["source_sha256"] == expected["source_sha256"]
    return metadata


def fit_fingerprint():
    metadata = assert_fit_provenance()
    return canonical_hash({key:metadata[key] for key in ("train_source_rows","test_source_rows","outer_theta","scaler_mean","scaler_scale","source_sha256")})


def query_provenance(path, write=False):
    metadata_path = path.with_suffix(".provenance.json")
    expected = {"kind":"GP_query_cache", "experiment_fingerprint":experiment_provenance()["fingerprint"],
                "fit_fingerprint":fit_fingerprint(), "cache_sha256":file_hash(path)}
    if write:
        save_json(metadata_path,expected)
    else:
        assert metadata_path.exists(), f"Unprovenanced query cache: {path.name}"
        assert json.loads(metadata_path.read_text()) == expected, f"Stale/tampered query cache: {path.name}"


def evaluation_provenance(directory, write=False):
    config=json.loads((directory/"completed.json").read_text())
    query=HERE/f"queries_{config['prior']}_{config['grid']}.npz"
    known=HERE/f"queries_known_loading_{config['prior']}.npz"
    query_provenance(query); query_provenance(known)
    expected={"kind":"joint_inverse_results", "experiment_fingerprint":experiment_provenance()["fingerprint"],
              "fit_fingerprint":fit_fingerprint(), "correlation_sha256":file_hash(HERE/"residual_correlation.csv"),
              "noise_sha256":file_hash(HERE/"observation_noise_standard_normals.npz"),
              "query_sha256":file_hash(query),"known_loading_query_sha256":file_hash(known),
              "outputs_sha256":{name:file_hash(directory/name) for name in (
                  "case_draw_results.csv","metrics_by_draw.csv","condition_summary.csv","zero_noise_posterior_masses.npz")}}
    destination=directory/"provenance.json"
    if write:
        save_json(destination,expected)
    else:
        assert destination.exists(), f"Unprovenanced inference cache: {directory.name}"
        assert json.loads(destination.read_text())==expected, f"Stale/tampered inference cache: {directory.name}"


def data():
    P = pd.read_csv(DATA / "parameters.csv")
    O = pd.read_csv(DATA / "outputs.csv")
    X, Y = P.to_numpy(float), O[OUTPUTS].to_numpy(float)
    permutation = np.random.default_rng(7).permutation(len(X))
    test, train = permutation[:82], permutation[82:]
    assert X.shape == (407, 45) and O.shape == (407, 20)
    assert np.isfinite(X).all() and np.isfinite(O.to_numpy(float)).all()
    return P, O, X, Y, train, test


def make_gp(kernel=None, optimize=True):
    if kernel is None:
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(1.0, (1e-2, 1e5), nu=2.5) + WhiteKernel(0.01, (1e-8, 10))
    return GaussianProcessRegressor(kernel=kernel, alpha=1e-10, normalize_y=True,
                                    optimizer="fmin_l_bfgs_b" if optimize else None,
                                    n_restarts_optimizer=3 if optimize else 0, random_state=0)


def fit_one(X, y, stage, output, scaler, warning_rows, fit_rows, fold=None):
    started = time.perf_counter()
    model = make_gp()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(scaler.transform(X), y)
    for item in caught:
        warning_rows.append({"stage": stage, "fold": fold, "output": output,
                             "category": item.category.__name__, "message": str(item.message)})
    params = model.kernel_.get_params()
    fit_rows.append({
        "stage": stage, "fold": fold, "output": output, "n_train": len(y),
        "constant": float(params["k1__k1__constant_value"]),
        "length_scale": float(params["k1__k2__length_scale"]),
        "white_noise_variance": float(params["k2__noise_level"]),
        "log_marginal_likelihood": float(model.log_marginal_likelihood_value_),
        "kernel_theta": json.dumps(model.kernel_.theta.tolist()),
        "elapsed_seconds": time.perf_counter() - started,
        "warnings": len(caught), "optimizer_starts": 4,
    })
    return model


def residual_correlation(residuals):
    centered = residuals - np.mean(residuals, axis=0)
    scale = np.std(residuals, axis=0, ddof=1)
    assert np.all(scale > 0)
    standardized = centered / scale
    fitted = LedoitWolf().fit(standardized)
    covariance = fitted.covariance_
    sd = np.sqrt(np.diag(covariance))
    corr = covariance / np.outer(sd, sd)
    corr = 0.5 * (corr + corr.T)
    assert np.linalg.eigvalsh(corr).min() > 0
    return corr, float(fitted.shrinkage_), scale


def fit_stage():
    P, O, X, Y, train, test = data()
    scaler = StandardScaler().fit(X[train])
    fits, warning_rows = [], []
    models = []
    for j, output in enumerate(OUTPUTS):
        models.append(fit_one(X[train], Y[train, j], "outer", output, scaler, warning_rows, fits))
        print(f"Outer GP {j+1}/8 fitted", flush=True)
    fold_id = np.full(len(train), -1, int)
    oof = np.zeros((len(train), 8))
    folds = list(KFold(5, shuffle=True, random_state=207).split(train))
    split_records = []
    for fold, (inner_train, inner_valid) in enumerate(folds):
        fold_id[inner_valid] = fold
        inner_scaler = StandardScaler().fit(X[train[inner_train]])
        assert set(train[inner_train]).isdisjoint(train[inner_valid])
        assert set(train[inner_train]).isdisjoint(test)
        split_records.append({"fold": fold, "train_source_rows": train[inner_train].tolist(),
                              "validation_source_rows": train[inner_valid].tolist(),
                              "scaler_mean": inner_scaler.mean_.tolist(), "scaler_scale": inner_scaler.scale_.tolist()})
        for j, output in enumerate(OUTPUTS):
            model = fit_one(X[train[inner_train]], Y[train[inner_train], j], "inner_oof", output,
                            inner_scaler, warning_rows, fits, fold)
            oof[inner_valid, j] = model.predict(inner_scaler.transform(X[train[inner_valid]]))
        print(f"Nested OOF fold {fold+1}/5 fitted", flush=True)
        pd.DataFrame(fits).to_csv(HERE / "gp_fits.csv", index=False)
    residuals = Y[train] - oof
    corr, shrinkage, residual_sd = residual_correlation(residuals)
    pd.DataFrame(corr, index=OUTPUTS, columns=OUTPUTS).to_csv(HERE / "residual_correlation.csv")
    residual_records = []
    for local_i, source_i in enumerate(train):
        for j, output in enumerate(OUTPUTS):
            residual_records.append({"case": int(source_i), "inner_fold": int(fold_id[local_i]), "output": output,
                                     "truth": Y[source_i, j], "oof_prediction": oof[local_i, j], "residual": residuals[local_i, j]})
    pd.DataFrame(residual_records).to_csv(HERE / "nested_oof_residuals.csv", index=False)
    pd.DataFrame(fits).to_csv(HERE / "gp_fits.csv", index=False)
    pd.DataFrame(warning_rows, columns=["stage", "fold", "output", "category", "message"]).to_csv(HERE / "warnings.csv", index=False)
    metadata = {
        "train_source_rows": train.tolist(), "test_source_rows": test.tolist(), "inner_splits": split_records,
        "output_names": OUTPUTS, "parameter_names": P.columns.tolist(),
        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
        "output_training_sd_population": np.std(Y[train], axis=0, ddof=0).tolist(),
        "outer_theta": [model.kernel_.theta.tolist() for model in models],
        "residual_correlation_shrinkage": shrinkage, "residual_sample_sd": residual_sd.tolist(),
        "source_sha256": {name: hashlib.sha256((DATA / name).read_bytes()).hexdigest() for name in ("parameters.csv", "outputs.csv")},
        "provenance": experiment_provenance(),
    }
    save_json(HERE / "fit_metadata.json", metadata)
    np.savez_compressed(HERE / "observation_noise_standard_normals.npz",
                        z=np.random.default_rng(11).standard_normal((64, len(test), 8)))
    print("All outer and nested fits saved", flush=True)


def load_models():
    P, O, X, Y, train, test = data()
    metadata = assert_fit_provenance()
    assert metadata["train_source_rows"] == train.tolist() and metadata["test_source_rows"] == test.tolist()
    scaler = StandardScaler().fit(X[train])
    models = []
    for j, theta in enumerate(metadata["outer_theta"]):
        kernel = make_gp().kernel.clone_with_theta(np.asarray(theta))
        model = make_gp(kernel, optimize=False).fit(scaler.transform(X[train]), Y[train, j])
        models.append(model)
    return P, O, X, Y, train, test, scaler, models, metadata


def axes(prior, n, X, train, av_i, load_i):
    if prior == "training_range":
        limits = np.array([[X[train, av_i].min(), X[train, av_i].max()],
                           [X[train, load_i].min(), X[train, load_i].max()]])
    else:
        limits = np.quantile(X[train][:, [av_i, load_i]], [0.01, 0.99], axis=0).T
    return np.linspace(*limits[0], n), np.linspace(*limits[1], n)


def prediction_stage(prior, n):
    target = HERE / f"queries_{prior}_{n}.npz"
    known_path = HERE / f"queries_known_loading_{prior}.npz"
    if target.exists() and known_path.exists():
        query_provenance(target)
        query_provenance(known_path)
        print(f"Reusing {target.name}", flush=True)
        return
    P, O, X, Y, train, test, scaler, models, metadata = load_models()
    av_i, load_i = list(P.columns).index("a,v"), list(P.columns).index("EDPshift,LV")
    av, load = axes(prior, n, X, train, av_i, load_i)
    AA, LL = np.meshgrid(av, load, indexing="ij")
    af, lf = AA.ravel(), LL.ravel()
    mu = np.empty((len(test), n*n, 8)); sd = np.empty_like(mu)
    zbase = scaler.transform(X[test])
    for start in range(0, len(test), 4):
        stop = min(start + 4, len(test))
        query = np.repeat(zbase[start:stop], n*n, axis=0)
        query[:, av_i] = np.tile((af-scaler.mean_[av_i])/scaler.scale_[av_i], stop-start)
        query[:, load_i] = np.tile((lf-scaler.mean_[load_i])/scaler.scale_[load_i], stop-start)
        for j, model in enumerate(models):
            m, s = model.predict(query, return_std=True)
            mu[start:stop, :, j] = m.reshape(stop-start, n*n)
            sd[start:stop, :, j] = s.reshape(stop-start, n*n)
        if start % 20 == 0:
            print(f"Queries {prior}/{n}: {stop}/{len(test)} cases", flush=True)
    np.savez_compressed(target, av_axis=av, load_axis=load, mu=mu, sd=sd)
    query_provenance(target,write=True)
    if not known_path.exists():
        av1, _ = axes(prior, 801, X, train, av_i, load_i)
        query = np.repeat(zbase, len(av1), axis=0)
        query[:, av_i] = np.tile((av1-scaler.mean_[av_i])/scaler.scale_[av_i], len(test))
        m, s = models[0].predict(query, return_std=True)
        np.savez_compressed(known_path, av_axis=av1, mu=m.reshape(len(test), -1), sd=s.reshape(len(test), -1))
        query_provenance(known_path,write=True)
    else:
        query_provenance(known_path)
    print(f"Saved {target.name}", flush=True)


def trapezoid_weights(axis):
    assert np.all(np.diff(axis) > 0)
    weights = np.empty(len(axis))
    weights[0] = (axis[1]-axis[0])/2
    weights[-1] = (axis[-1]-axis[-2])/2
    weights[1:-1] = (axis[2:]-axis[:-2])/2
    return weights


def density_quantile(axis, density, q):
    """Invert a piecewise-linear density exactly within its containing grid segment."""
    h = np.diff(axis)
    area = 0.5 * (density[:, :-1] + density[:, 1:]) * h
    cdf = np.concatenate([np.zeros((len(density), 1)), np.cumsum(area, axis=1)], axis=1)
    target = q * cdf[:, -1]
    idx = np.sum(cdf < target[:, None], axis=1) - 1
    idx = np.clip(idx, 0, len(axis)-2)
    row = np.arange(len(density))
    left_p = density[row, idx]
    slope = (density[row, idx+1] - left_p) / h[idx]
    residual = target - cdf[row, idx]
    discriminant = np.maximum(left_p*left_p + 2*slope*residual, 0)
    denom = left_p + np.sqrt(discriminant)
    distance = np.divide(2*residual, denom, out=np.zeros_like(residual), where=denom > 0)
    return axis[idx] + np.clip(distance, 0, h[idx])


def marginal_stats(axis, density):
    weights = trapezoid_weights(axis)
    normalizer = np.sum(density * weights, axis=1)
    density = density / normalizer[:, None]
    mass = density * weights
    mean = mass @ axis
    lower = density_quantile(axis, density, 0.025)
    upper = density_quantile(axis, density, 0.975)
    mode_index = np.argmax(density, axis=1)
    return {"mean": mean, "lower95": lower, "upper95": upper,
            "width95": upper-lower, "mode": axis[mode_index],
            "mode_on_endpoint": (mode_index == 0) | (mode_index == len(axis)-1)}


def covariance(sd, noise_sd, corr):
    value = sd[:, :, None] * corr[None, :, :] * sd[:, None, :]
    indices = np.arange(len(noise_sd))
    value[:, indices, indices] += noise_sd**2
    return value


def likelihood(obs, mu, sd, noise_sd, corr):
    cov = covariance(sd, noise_sd, corr)
    sign, logdet = np.linalg.slogdet(cov)
    assert np.all(sign > 0)
    inverse = np.linalg.inv(cov)
    diff = obs[:, None, :] - mu[None, :, :]
    quad = np.einsum("bgi,gij,bgj->bg", diff, inverse, diff, optimize=True)
    return -0.5 * (quad + logdet[None, :] + len(noise_sd)*np.log(2*np.pi))


def known_log_likelihood(obs, mu, sd, noise_sd):
    var = sd**2 + noise_sd**2
    return -0.5 * ((obs[:, None]-mu[None, :])**2/var[None, :] + np.log(2*np.pi*var)[None, :])


def invariance_checks():
    rng = np.random.default_rng(9107)
    r = rng.normal(size=(325, 8)); r[:, 1] += 0.7*r[:, 0]
    corr1, _, _ = residual_correlation(r)
    scales = np.logspace(-3, 3, 8)
    corr2, _, _ = residual_correlation(r * scales)
    unit_error = float(np.max(np.abs(corr1-corr2)))
    assert unit_error < 1e-12
    sd = np.array([[1.0, 2.0], [1.7, 0.8]])
    R = np.array([[1., .8], [.8, 1.]])
    zero, positive = covariance(sd, np.zeros(2), R), covariance(sd, np.array([.5, .8]), R)
    assert np.allclose(positive[:, 0, 1], zero[:, 0, 1], atol=1e-14)
    assert np.allclose(np.diagonal(positive-zero, axis1=1, axis2=2), [.25,.64])
    axis = np.linspace(0, 1, 61)
    w = trapezoid_weights(axis)
    raw = np.exp(-((axis[:, None]-.4)**2 + (axis[None, :]-.6)**2)/.05)
    density = (raw * w[None, :]).sum(axis=1)[None, :]
    original = marginal_stats(axis, density)
    # Integrate flattened entries by coordinate labels; arbitrary tie ordering must agree.
    av, load = np.meshgrid(np.arange(61), np.arange(61), indexing="ij")
    permutation = rng.permutation(raw.size)
    agg = np.zeros(61)
    np.add.at(agg, av.ravel()[permutation], (raw*w[None, :]).ravel()[permutation])
    permuted = marginal_stats(axis, agg[None, :])
    order_error = max(float(np.max(np.abs(original[key].astype(float)-permuted[key].astype(float)))) for key in original)
    assert order_error < 1e-12
    flat = marginal_stats(axis, np.ones((1, len(axis))))
    assert abs(flat["lower95"][0]-.025) < 1e-12 and abs(flat["upper95"][0]-.975) < 1e-12
    # Joint MAP is at av=1 but the marginal MAP is av=0; test aggregation explicitly.
    mass = np.array([[.26, .25], [.49, 0.]])
    assert np.argmax(mass.sum(axis=1)) == 0 and np.unravel_index(np.argmax(mass), mass.shape)[0] == 1
    checks = {"status": "PASS", "unit_invariance_max_abs_correlation_error": unit_error,
              "tie_order_invariance_max_abs_statistic_error": order_error,
              "independent_noise_leaves_offdiagonal_covariance_unchanged": True,
              "uniform_prior_quantiles_exact": True, "joint_vs_marginal_mode_distinction_checked": True}
    save_json(HERE / "invariance_checks.json", checks)
    return checks


CASE_FIELDS = ["prior", "joint_grid", "strategy", "noise_frac", "draw", "case", "truth_av", "truth_loading",
               "av_mean", "av_lower95", "av_upper95", "av_width95", "av_mode", "av_mode_on_endpoint", "av_coverage95", "av_truth_outside_prior",
               "loading_mean", "loading_lower95", "loading_upper95", "loading_width95", "loading_mode", "loading_mode_on_endpoint", "loading_coverage95", "loading_truth_outside_prior"]


def evaluation_stage(prior, n):
    directory = HERE / f"evaluation_{prior}_{n}"
    directory.mkdir(exist_ok=True)
    target = directory / "case_draw_results.csv"
    if (directory / "completed.json").exists():
        evaluation_provenance(directory)
        print(f"Reusing completed {directory.name}", flush=True)
        return
    query_provenance(HERE/f"queries_{prior}_{n}.npz")
    query_provenance(HERE/f"queries_known_loading_{prior}.npz")
    P, O, X, Y, train, test = data()
    av_i, load_i = list(P.columns).index("a,v"), list(P.columns).index("EDPshift,LV")
    with np.load(HERE / f"queries_{prior}_{n}.npz") as cache:
        av, load, mu_all, sd_all = [cache[k] for k in ("av_axis", "load_axis", "mu", "sd")]
    with np.load(HERE / f"queries_known_loading_{prior}.npz") as cache:
        av_known, mu_known, sd_known = [cache[k] for k in ("av_axis", "mu", "sd")]
    with np.load(HERE / "observation_noise_standard_normals.npz") as cache:
        znoise = cache["z"]
    corr = pd.read_csv(HERE / "residual_correlation.csv", index_col=0).to_numpy(float)
    output_sd = np.std(Y[train], axis=0, ddof=0)
    av_w, load_w = trapezoid_weights(av), trapezoid_weights(load)
    quad_w = np.outer(av_w, load_w).ravel()
    zero_posteriors = np.zeros((len(test), 5, n, n))
    zero_known = np.zeros((len(test), len(av_known)))
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CASE_FIELDS)
        writer.writeheader()
        for local, source_i in enumerate(test):
            truth_av, truth_load = X[source_i, av_i], X[source_i, load_i]
            for nf in NOISE:
                draws = 1 if nf == 0 else 64
                obs = Y[source_i][None, :] + nf*output_sd[None, :]*znoise[:draws, local, :]
                for strategy_i, strategy in enumerate(STRATEGIES):
                    if strategy_i == 0:
                        ll = known_log_likelihood(obs[:, 0], mu_known[local], sd_known[local], nf*output_sd[0])
                        logz = logsumexp(ll + np.log(trapezoid_weights(av_known))[None, :], axis=1)
                        density = np.exp(ll - logz[:, None])
                        av_summary = marginal_stats(av_known, density)
                        loading_summary = None
                        if nf == 0:
                            zero_known[local] = density[0] * trapezoid_weights(av_known)
                    else:
                        ids = np.array([0]) if strategy_i == 1 else np.arange(4 if strategy_i <= 3 else 8)
                        R = corr[np.ix_(ids, ids)] if "correlation-aware" in strategy else np.eye(len(ids))
                        ll = likelihood(obs[:, ids], mu_all[local][:, ids], sd_all[local][:, ids], nf*output_sd[ids], R)
                        logz = logsumexp(ll + np.log(quad_w)[None, :], axis=1)
                        density = np.exp(ll-logz[:, None]).reshape(draws, n, n)
                        av_density = np.sum(density * load_w[None, None, :], axis=2)
                        load_density = np.sum(density * av_w[None, :, None], axis=1)
                        av_summary = marginal_stats(av, av_density)
                        loading_summary = marginal_stats(load, load_density)
                        assert np.max(np.abs(np.sum(density*quad_w.reshape(1,n,n), axis=(1,2))-1)) < 1e-10
                        if nf == 0:
                            zero_posteriors[local, strategy_i-1] = density[0]*quad_w.reshape(n,n)
                    for draw in range(draws):
                        record = {"prior": prior, "joint_grid": n, "strategy": strategy, "noise_frac": nf,
                                  "draw": draw, "case": int(source_i), "truth_av": truth_av, "truth_loading": truth_load,
                                  "av_truth_outside_prior": bool(truth_av < av[0] or truth_av > av[-1]),
                                  "loading_truth_outside_prior": bool(truth_load < load[0] or truth_load > load[-1])}
                        for name, summary, truth in (("av", av_summary, truth_av), ("loading", loading_summary, truth_load)):
                            if summary is None:
                                for key in ("mean", "lower95", "upper95", "width95", "mode", "mode_on_endpoint", "coverage95"):
                                    record[f"{name}_{key}"] = ""
                            else:
                                for key in ("mean", "lower95", "upper95", "width95", "mode", "mode_on_endpoint"):
                                    record[f"{name}_{key}"] = summary[key][draw]
                                record[f"{name}_coverage95"] = bool(summary["lower95"][draw] <= truth <= summary["upper95"][draw])
                        writer.writerow(record)
            if local % 10 == 0:
                print(f"Inference {prior}/{n}: {local+1}/{len(test)} cases", flush=True)
    np.savez_compressed(directory / "zero_noise_posterior_masses.npz", joint=zero_posteriors, known_loading=zero_known,
                        av_axis=av, load_axis=load, av_axis_known=av_known, cases=test,
                        joint_strategies=np.array(STRATEGIES[1:]))
    summary_stage(prior, n)
    save_json(directory / "completed.json", {"status": "COMPLETE", "expected_case_draw_rows": 82*6*(1+64*5),
                                           "prior": prior, "grid": n, "av_range": [av[0],av[-1]], "loading_range": [load[0],load[-1]]})
    evaluation_provenance(directory,write=True)
    print(f"Saved all inference for {prior}/{n}", flush=True)


def summary_stage(prior, n):
    directory = HERE / f"evaluation_{prior}_{n}"
    cases = pd.read_csv(directory / "case_draw_results.csv")
    assert len(cases) == 82*6*(1+64*5)
    assert cases.duplicated(["strategy", "noise_frac", "draw", "case"]).sum() == 0
    records = []
    for (strategy, nf, draw), block in cases.groupby(["strategy", "noise_frac", "draw"], sort=False):
        assert len(block) == 82
        row = {"prior": prior, "joint_grid": n, "strategy": strategy, "noise_frac": nf, "draw": draw, "n_cases": len(block)}
        for parameter in ("av", "loading"):
            truth = block[f"truth_{parameter}"]
            if block[f"{parameter}_mean"].isna().all():
                continue
            error = block[f"{parameter}_mean"] - truth
            covered = ((block[f"{parameter}_lower95"] <= truth) & (truth <= block[f"{parameter}_upper95"]))
            covered_count = int(covered.sum())
            exact = binomtest(covered_count, len(block)).proportion_ci(confidence_level=.95, method="exact")
            row.update({f"{parameter}_mae": np.mean(np.abs(error)), f"{parameter}_bias": np.mean(error),
                        f"{parameter}_rmse": np.sqrt(np.mean(error**2)), f"{parameter}_coverage95": covered.mean(),
                        f"{parameter}_covered": covered_count, f"{parameter}_coverage_exact95_low": exact.low,
                        f"{parameter}_coverage_exact95_high": exact.high,
                        f"{parameter}_mean_width95": block[f"{parameter}_width95"].mean(),
                        f"{parameter}_marginal_mode_endpoint_rate": block[f"{parameter}_mode_on_endpoint"].mean()})
        records.append(row)
    metrics = pd.DataFrame(records)
    metrics.to_csv(directory / "metrics_by_draw.csv", index=False)
    summaries = []
    metric_cols = [col for col in metrics if col.startswith(("av_", "loading_"))]
    for (strategy, nf), block in metrics.groupby(["strategy", "noise_frac"], sort=False):
        row = {"prior": prior, "joint_grid": n, "strategy": strategy, "noise_frac": nf,
               "n_cases": 82, "noise_draws": len(block)}
        for column in metric_cols:
            values = block[column].dropna()
            if len(values):
                row[column+"_mean"] = values.mean()
                row[column+"_noise_q05"] = values.quantile(.05)
                row[column+"_noise_q95"] = values.quantile(.95)
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(directory / "condition_summary.csv", index=False)
    case_averages = cases.groupby(["strategy", "noise_frac", "case"], sort=False).agg(
        av_mean=("av_mean", "mean"), av_width95=("av_width95", "mean"),
        loading_mean=("loading_mean", "mean"), loading_width95=("loading_width95", "mean"),
        truth_av=("truth_av", "first"), truth_loading=("truth_loading", "first"))
    case_averages.to_csv(directory / "case_average_summary.csv")


def convergence_stage(prior, coarse=61, fine=121):
    a_dir, b_dir = [HERE / f"evaluation_{prior}_{n}" for n in (coarse,fine)]
    assert fine>coarse
    evaluation_provenance(a_dir); evaluation_provenance(b_dir)
    a = pd.read_csv(a_dir / "condition_summary.csv").set_index(["strategy","noise_frac"])
    b = pd.read_csv(b_dir / "condition_summary.csv").set_index(["strategy","noise_frac"])
    settings = json.loads((b_dir / "completed.json").read_text())
    widths = {"av": np.diff(settings["av_range"])[0], "loading": np.diff(settings["loading_range"])[0]}
    rows = []
    for strategy, nf in a.index:
        for parameter in ("av", "loading"):
            if parameter == "loading" and strategy == STRATEGIES[0]:
                continue
            mae_diff = abs(a.loc[(strategy,nf),parameter+"_mae_mean"] - b.loc[(strategy,nf),parameter+"_mae_mean"])
            width_diff = abs(a.loc[(strategy,nf),parameter+"_mean_width95_mean"] - b.loc[(strategy,nf),parameter+"_mean_width95_mean"])
            coverage_diff = abs(a.loc[(strategy,nf),parameter+"_coverage95_mean"] - b.loc[(strategy,nf),parameter+"_coverage95_mean"])
            cov_tol = 1/82 if nf == 0 else .01
            mae_tol = .002 if parameter == "av" else .002*widths["loading"]/widths["av"]
            width_tol = .01*widths[parameter]
            rows.append({"prior":prior,"coarse_grid":coarse,"fine_grid":fine,"strategy":strategy,"noise_frac":nf,"parameter":parameter,
                         "mae_abs_difference":mae_diff,"mae_tolerance":mae_tol,
                         "width_abs_difference":width_diff,"width_tolerance":width_tol,
                         "coverage_abs_difference":coverage_diff,"coverage_tolerance":cov_tol,
                         "aggregate_tolerances_pass":bool(mae_diff <= mae_tol+1e-14 and width_diff <= width_tol+1e-14 and coverage_diff <= cov_tol+1e-14)})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(HERE / f"grid_convergence_{prior}_{coarse}_{fine}.csv", index=False)
    # Explicitly compare every paired case/draw endpoint, not only aggregate metrics.
    columns = ["strategy","noise_frac","draw","case","av_lower95","av_upper95","loading_lower95","loading_upper95"]
    ca = pd.read_csv(a_dir/"case_draw_results.csv", usecols=columns).set_index(columns[:4]).sort_index()
    cb = pd.read_csv(b_dir/"case_draw_results.csv", usecols=columns).set_index(columns[:4]).sort_index()
    assert ca.index.equals(cb.index)
    endpoints = []
    for column in columns[4:]:
        difference = np.abs(ca[column]-cb[column]).dropna()
        parameter = column.split("_")[0]
        tolerance = widths[parameter]/(fine-1)
        endpoints.append({"quantity":column,"max_abs_difference":float(difference.max()),
                          "fine_grid_step_tolerance":float(tolerance),"n_compared":len(difference),
                          "n_exceeding":int((difference > tolerance+1e-12).sum()),
                          "fraction_exceeding":float((difference > tolerance+1e-12).mean())})
    endpoint_table = pd.DataFrame(endpoints)
    endpoint_table.to_csv(HERE / f"grid_endpoint_comparison_{prior}_{coarse}_{fine}.csv", index=False)
    report = {"prior":prior,"coarse_grid":coarse,"fine_grid":fine,
              "aggregate_all_pass":bool(comparison.aggregate_tolerances_pass.all()),
              "aggregate_failed_rows":int((~comparison.aggregate_tolerances_pass).sum()),
              "endpoint_all_pass":bool(endpoint_table.fraction_exceeding.eq(0).all()),
              "max_av_mae_abs_difference":float(comparison.loc[comparison.parameter.eq("av"),"mae_abs_difference"].max()),
              "max_loading_mae_abs_difference":float(comparison.loc[comparison.parameter.eq("loading"),"mae_abs_difference"].max())}
    save_json(HERE / f"grid_convergence_{prior}_{coarse}_{fine}.json", report)
    print(json.dumps(report), flush=True)
    return report


def main():
    global DATA
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all","fit","predict","evaluate","convergence","tests"], default="all")
    parser.add_argument("--prior", choices=SETTINGS["priors"])
    parser.add_argument("--grid", type=int)
    parser.add_argument("--coarse-grid", type=int, default=61)
    parser.add_argument("--fine-grid", type=int, default=121)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    DATA=args.data.resolve()
    HERE.mkdir(parents=True, exist_ok=True)
    config_path=HERE/"prespecified_config.json"
    if config_path.exists():
        assert json.loads(config_path.read_text())==SETTINGS, "Existing prespecified configuration differs"
    else:
        save_json(config_path,SETTINGS)
    if args.stage!="tests" and (HERE/"fit_metadata.json").exists():
        assert_fit_provenance()
    environment = {"python":sys.version,"platform":platform.platform(),
                   "versions":{name:importlib.metadata.version(name) for name in ("numpy","scipy","scikit-learn","pandas")},
                   "thread_environment":{name:os.environ[name] for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS")}}
    save_json(HERE / "environment.json", environment)
    started = time.perf_counter()
    command = {"argv":sys.argv,"stage":args.stage,"start_unix":time.time()}
    try:
        invariance_checks()
        if args.stage in ("fit","all") and not (HERE / "fit_metadata.json").exists():
            fit_stage()
        priors = [args.prior] if args.prior else SETTINGS["priors"]
        grids = [args.grid] if args.grid else SETTINGS["joint_grids"]
        for prior in priors:
            for n in grids:
                if args.stage in ("predict","all"):
                    prediction_stage(prior,n)
                if args.stage in ("evaluate","all"):
                    evaluation_stage(prior,n)
            if args.stage in ("convergence","all"):
                coarse, fine = args.coarse_grid, args.fine_grid
                if args.grid is not None and args.grid > fine:
                    coarse, fine = fine, args.grid
                assert fine > coarse, "Convergence requires two distinct grid sizes"
                convergence_stage(prior, coarse, fine)
        command["exit_code"] = 0
    except BaseException as exc:
        command["exit_code"] = 1
        command["exception"] = repr(exc)
        raise
    finally:
        command["elapsed_seconds"] = time.perf_counter()-started
        with (HERE/"executed_commands.jsonl").open("a",encoding="utf-8") as handle:
            handle.write(json.dumps(command)+"\n")
    print(f"Stage {args.stage} finished in {command['elapsed_seconds']:.1f}s",flush=True)


if __name__ == "__main__":
    main()
