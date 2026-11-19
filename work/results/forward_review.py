"""Paired forward experiment for the reviewer-requested dimensionality sweep."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import platform
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy.stats import norm
import sklearn
from joblib import Parallel, delayed, parallel_config
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import BayesianRidge, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RESULT_ROOT = Path(__file__).resolve().parent
PROJECT = RESULT_ROOT.parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
from exp_revision_realdata import Z95, kernel_hypers, make_gp, metrics, paired


SWEEP = (4, 8, 16, 24, 32, 45)
NOMINAL_LEVELS = (0.50, 0.68, 0.80, 0.90, 0.95, 0.99)
METRICS = ("RMSE", "MAE", "R2", "Cov95", "Width95", "secs")


def rank_mi(X, y):
    scores = mutual_info_regression(X, y, random_state=0)
    return np.argsort(scores)[::-1], scores


class MIScreen(TransformerMixin, BaseEstimator):
    """Keep the highest MI inputs, using only the training partition passed to fit."""

    def __init__(self, k=8):
        self.k = k

    def fit(self, X, y):
        self.indices_ = rank_mi(X, y)[0][:self.k]
        return self

    def transform(self, X):
        return X[:, self.indices_]


def warning_records(events, unit, model):
    return [
        dict(unit=unit, model=model, warning=event.category.__name__,
             message=str(event.message), source=Path(event.filename).name, line=event.lineno)
        for event in events
    ]


def run_fold(rep, fold, train, test, X, y, inputs, args, out):
    unit = f"r{rep}f{fold}"
    print(f"{unit}: started", flush=True)
    Xtr, Xte, ytr, yte = X[train], X[test], y[train], y[test]
    scaler = StandardScaler().fit(Xtr)
    Ztr, Zte = scaler.transform(Xtr), scaler.transform(Xte)
    order, mi = rank_mi(Xtr, ytr)
    result = dict(metrics=[], predictions=[], hyperparameters=[], mi=[], tuning=[], warnings=[])
    for index, feature in enumerate(order, 1):
        result["mi"].append(dict(unit=unit, rep=rep, fold=fold, rank=index,
                                 input=inputs[feature], mi_nats=float(mi[feature])))

    def save(name, k, mu, sd, seconds):
        result["metrics"].append(dict(unit=unit, rep=rep, fold=fold, model=name, k=k,
                                      train_n=len(train), test_n=len(test), secs=seconds,
                                      **metrics(yte, mu, sd)))
        if sd is None:
            sd = [None] * len(yte)
        for case, truth, mean, std in zip(test, yte, mu, sd, strict=True):
            lo = None if std is None else float(mean - Z95 * std)
            hi = None if std is None else float(mean + Z95 * std)
            result["predictions"].append(dict(
                unit=unit, rep=rep, fold=fold, model=name, k=k, case=int(case),
                truth=float(truth), mean=float(mean), sd=None if std is None else float(std),
                lower95=lo, upper95=hi, covered95=None if std is None else bool(lo <= truth <= hi),
            ))

    def fit(name, k, model, training, evaluation, interval=False):
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as events:
            warnings.simplefilter("always")
            model.fit(training, ytr)
            if interval:
                mu, sd = model.predict(evaluation, return_std=True)
            else:
                mu, sd = model.predict(evaluation), None
        result["warnings"].extend(warning_records(events, unit, name))
        save(name, k, mu, sd, time.perf_counter() - started)

    p = X.shape[1]
    fit("Mean predictor", p, DummyRegressor(), Ztr, Zte)
    for label, index in (("all45", np.arange(p)), ("top8", order[:8])):
        k = len(index)
        fixed_train, fixed_test = Ztr[:, index], Zte[:, index]
        fit(f"Ridge [{label}]", k, RidgeCV(alphas=np.logspace(-3, 3, 25)), fixed_train, fixed_test)
        fit(f"BayesianRidge [{label}]", k, BayesianRidge(), fixed_train, fixed_test, interval=True)
        fit(f"GradBoost-fixed [{label}]", k,
            GradientBoostingRegressor(n_estimators=300, learning_rate=0.03,
                                      max_depth=2, random_state=0),
            fixed_train, fixed_test)
        fit(f"RandForest-fixed [{label}]", k,
            RandomForestRegressor(n_estimators=500, random_state=0, n_jobs=1),
            fixed_train, fixed_test)

        inner_cv = KFold(n_splits=3, shuffle=True, random_state=1000 + 5 * rep + fold)
        grids = (
            ("GradBoost", GradientBoostingRegressor(random_state=0),
             {"model__n_estimators": [200, 500], "model__learning_rate": [0.03, 0.1],
              "model__max_depth": [2, 3, 4]}),
            ("RandForest", RandomForestRegressor(n_estimators=500, random_state=0, n_jobs=1),
             {"model__max_features": [0.2, 0.5, 1.0], "model__min_samples_leaf": [1, 3]}),
        )
        for kind, estimator, grid in grids:
            if args.smoke:
                grid = {key: values[:1] for key, values in grid.items()}
                if kind == "RandForest":
                    estimator.set_params(n_estimators=20)
                else:
                    grid["model__n_estimators"] = [20]
            steps = []
            if k < p:
                steps.append(("mi", MIScreen(k)))
            steps.extend([("scale", StandardScaler()), ("model", estimator)])
            model = GridSearchCV(Pipeline(steps), grid, cv=inner_cv, n_jobs=1,
                                 scoring="neg_root_mean_squared_error", error_score="raise")
            name = f"{kind}-tuned [{label}]"
            fit(name, k, model, Xtr, Xte)
            if k < p:
                np.testing.assert_array_equal(model.best_estimator_.named_steps["mi"].indices_, index)
            result["tuning"].append(dict(
                unit=unit, model=name, inner_folds=3, candidates=len(model.cv_results_["params"]),
                inner_rmse=-float(model.best_score_),
                best_params={key.removeprefix("model__"): value for key, value in model.best_params_.items()},
            ))
    print(f"{unit}: baseline fits complete", flush=True)

    for k in (SWEEP if not args.smoke else (4, 8, 45)):
        index = order[:k] if k < p else np.arange(p)
        for ard in (False, True):
            model = make_gp(k, ard, args.restarts)
            name = f"GP-{'ARD' if ard else 'iso'} [k={k}]"
            fit(name, k, model, Ztr[:, index], Zte[:, index], interval=True)
            h = kernel_hypers(model)
            length_scales = h["ls"] if ard else h["ls"] * k
            for feature, length in zip(index, length_scales, strict=True):
                result["hyperparameters"].append(dict(
                    unit=unit, rep=rep, fold=fold, model=name, k=k, input=inputs[feature],
                    length_scale=length, const=h["const"], noise_var=h["noise"],
                    log_marginal_likelihood=float(model.log_marginal_likelihood_value_),
                    optimizer_starts=1 + args.restarts,
                ))
        print(f"{unit}: k={k} both GP fits complete", flush=True)

    checkpoint = out / "folds" / f"{unit}.json"
    temporary = checkpoint.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    temporary.replace(checkpoint)
    print(f"{unit}: complete ({len(result['warnings'])} warnings saved)", flush=True)
    return result


def save_comparisons(folds, out, smoke):
    if smoke:
        return
    pairs = []
    for k in SWEEP:
        pairs.append(("kernel at fixed k", f"GP-ARD [k={k}]", f"GP-iso [k={k}]"))
        if k != 45:
            for kind in ("iso", "ARD"):
                pairs.append(("screening at fixed kernel", f"GP-{kind} [k={k}]", f"GP-{kind} [k=45]"))
    for model in folds["model"].unique():
        if not model.startswith("GP-"):
            label = "top8" if "[top8]" in model else "all45"
            k = 8 if label == "top8" else 45
            for kind in ("iso", "ARD"):
                pairs.append(("GP against baseline at matched k", f"GP-{kind} [k={k}]", model))

    per_fold, summary = [], []
    wide = folds.pivot(index=["unit", "rep", "fold"], columns="model", values="RMSE").reset_index()
    for label, a, b in pairs:
        differences = wide[["unit", "rep", "fold"]].assign(A=a, B=b, comparison=label,
                                                          RMSE_difference=wide[a] - wide[b])
        per_fold.append(differences)
        for subset, frame in [("all_repeats", folds), ("seed42", folds[folds["rep"] == 0])]:
            row = paired(frame, a, b, label)
            if row:
                row["subset"] = subset
                row["folds_A_lower"] = int((differences.loc[
                    differences["rep"] == 0 if subset == "seed42" else differences["rep"] >= 0,
                    "RMSE_difference"] < 0).sum())
                summary.append(row)
    pd.concat(per_fold, ignore_index=True).to_csv(out / "paired_rmse_by_fold.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "paired_rmse_summary.csv", index=False)


def write_tables(results, out, smoke):
    keys = ("metrics", "predictions", "hyperparameters", "mi", "tuning", "warnings")
    tables = {key: pd.DataFrame([row for fold in results for row in fold[key]]) for key in keys}
    names = dict(metrics="cv_by_fold", predictions="held_out_predictions",
                 hyperparameters="gp_hyperparameters", mi="mi_ranks_by_fold",
                 tuning="tuned_tree_settings", warnings="warnings_by_fit")
    if len(tables["warnings"]) == 0:
        tables["warnings"] = pd.DataFrame(columns=["unit", "model", "warning", "message", "source", "line"])
    for key, name in names.items():
        tables[key].to_csv(out / f"{name}.csv", index=False)

    folds, predictions = tables["metrics"], tables["predictions"]
    for label, frame in [("all_repeats", folds), ("seed42", folds[folds["rep"] == 0])]:
        grouped = frame.groupby(["model", "k"], sort=False)
        summary = grouped[list(METRICS)].agg(["mean", "std"])
        summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
        summary.insert(0, "folds", grouped.size())
        summary.reset_index().to_csv(out / f"cv_summary_{label}.csv", index=False)
    grouped = folds.groupby(["rep", "model", "k"], sort=False)
    grouped[list(METRICS)].mean().reset_index().to_csv(out / "cv_mean_by_repeat.csv", index=False)
    save_comparisons(folds, out, smoke)

    coverages = []
    for (unit, model), pred in predictions.dropna(subset=["sd"]).groupby(["unit", "model"], sort=False):
        for level in NOMINAL_LEVELS:
            delta = Z95 if level == 0.95 else norm.ppf((1 + level) / 2)
            half_width = delta * pred["sd"]
            covered = (pred["truth"].between(pred["mean"] - half_width, pred["mean"] + half_width)).sum()
            coverages.append(dict(unit=unit, model=model, nominal=level, n_covered=int(covered),
                                  n_test=len(pred), coverage=float(covered / len(pred)),
                                  mean_width=float(2 * half_width.mean())))
    coverage = pd.DataFrame(coverages)
    coverage.to_csv(out / "coverage_by_fold.csv", index=False)
    pooled = coverage.groupby(["model", "nominal"], sort=False).agg(
        fold_mean_coverage=("coverage", "mean"), fold_sd_coverage=("coverage", "std"),
        fold_mean_width=("mean_width", "mean"), n_covered=("n_covered", "sum"), n_test=("n_test", "sum"),
    )
    pooled["pooled_coverage"] = pooled["n_covered"] / pooled["n_test"]
    pooled.reset_index().to_csv(out / "coverage_summary.csv", index=False)

    full_ard = tables["hyperparameters"].query("model == 'GP-ARD [k=45]'")
    ranking = full_ard.groupby("input")["length_scale"].agg(["median", "min", "max"])
    ranking.sort_values("median").to_csv(out / "ard45_length_scale_rank.csv")

    print(f"Completed {len(results)} outer fold fits ({len(folds)} model/fold rows), "
          f"{len(predictions)} held-out rows, and {len(tables['warnings'])} warning events.")
    print("Warning counts:", dict(Counter(tables["warnings"]["warning"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--restarts", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    expected_k = (4, 8, 45) if args.smoke else SWEEP
    if RESULT_ROOT not in out.parents or out.exists():
        parser.error("--out must be a new directory under work/results")
    if args.repeats < 1 or args.restarts < 0 or args.jobs < 1:
        parser.error("invalid repeat, restart, or job count")
    inputs = pd.read_csv(args.data / "parameters.csv")
    outputs = pd.read_csv(args.data / "outputs.csv")
    X, y = inputs.to_numpy(dtype=float), outputs["EDV,lv"].to_numpy(dtype=float)
    assert inputs.shape == (407, 45) and outputs.shape == (407, 20)
    assert np.isfinite(X).all() and np.isfinite(outputs.to_numpy(dtype=float)).all()
    (out / "folds").mkdir(parents=True)
    settings = dict(
        target="EDV,lv", repeats=1 if args.smoke else args.repeats,
        outer_seeds=[42] if args.smoke else list(range(42, 42 + args.repeats)),
        inner_seed_formula="1000 + 5 * repeat + fold", k_values=list(expected_k),
        gp_restarts=args.restarts, jobs=args.jobs, smoke=args.smoke,
        data=str(args.data.resolve()), python=platform.python_version(),
        numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
        sklearn=sklearn.__version__, command=[sys.executable, *sys.argv],
    )
    (out / "run_settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(settings, indent=2), flush=True)
    tasks = [
        (rep, fold, train, test)
        for rep, seed in enumerate(settings["outer_seeds"])
        for fold, (train, test) in enumerate(KFold(n_splits=5, shuffle=True, random_state=seed).split(X))
    ]
    if args.smoke:
        tasks = tasks[:1]
    with parallel_config(backend="loky", inner_max_num_threads=1,
                         temp_folder=os.environ.get("TEMP")):
        stream = Parallel(n_jobs=args.jobs, verbose=10, return_as="generator")(
            delayed(run_fold)(rep, fold, train, test, X, y, inputs.columns.tolist(), args, out)
            for rep, fold, train, test in tasks
        )
        results = []
        for fold in stream:
            results.append(fold)
            if len(results) == 5 and len(tasks) > 5:
                checkpoint = out / "checkpoint_seed42"
                checkpoint.mkdir()
                write_tables(results, checkpoint, smoke=False)
                print("Seed 42 checkpoint tables committed", flush=True)
    write_tables(results, out, args.smoke)


if __name__ == "__main__":
    main()
