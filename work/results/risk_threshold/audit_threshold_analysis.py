"""Independently verify saved threshold probabilities, metrics, counts and intervals."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, log_loss, precision_score, recall_score,
                             roc_auc_score)


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "_runtime" / "data" / "fourchamber"
SOURCE = HERE.parent / "reviewer_inverse"
MODELS = ("Full-45 isotropic", "Screened-8 ARD")
GRIDS = ("Training range", "Training 1st–99th")
THRESHOLDS = (.8, 1.0, 1.2)
KEY = ["emulator", "grid", "threshold", "noise_scale", "noise_ratio"]


def check_close(actual, expected, label):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12, equal_nan=True,
                               err_msg=label)


def cp(numerator, denominator):
    if denominator == 0:
        return np.nan, np.nan
    return (0 if numerator == 0 else beta.ppf(.025, numerator, denominator - numerator + 1),
            1 if numerator == denominator else beta.ppf(.975, numerator + 1, denominator - numerator))


def run():
    setting = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))
    source = json.loads((SOURCE / "inverse_robustness_metadata.json").read_text(encoding="utf-8"))
    arrays = np.load(HERE / "posterior_probabilities.npz")
    summary = pd.read_csv(HERE / "condition_summary.csv")
    by_draw = pd.read_csv(HERE / "metrics_by_draw.csv")
    by_case = pd.read_csv(HERE / "probabilities_by_case.csv")
    reliability = pd.read_csv(HERE / "reliability_zero_noise.csv")
    bootstrap = pd.read_csv(HERE / "zero_noise_case_bootstrap.csv")
    baseline = pd.read_csv(HERE / "baseline_metrics.csv")
    reconciliation = pd.read_csv(HERE / "posterior_reconciliation.csv")
    assert len(summary) == 108 and len(by_draw) == 6156
    assert len(by_case) == 8856 and len(reliability) == 60
    assert len(bootstrap) == 12 and len(baseline) == 12 and len(reconciliation) == 36
    assert not summary.duplicated(KEY).any()
    assert not by_case.duplicated(KEY + ["case"]).any()
    assert not by_draw.duplicated(KEY + ["draw"]).any()
    train, test = np.array(setting["train_ids"]), arrays["case_id"]
    assert setting["holdout_ids"] == source["holdout_ids"] == test.tolist()
    assert setting["train_ids"] == source["train_ids"]
    assert len(train) == 325 and len(test) == 82 and len(set(test)) == 82
    assert set(train).isdisjoint(test) and set(np.r_[train, test]) == set(range(407))
    table = pd.read_csv(DATA / "parameters.csv")
    y = pd.read_csv(DATA / "outputs.csv")["EDV,lv"].to_numpy()
    truth = table["a,v"].to_numpy()[test]
    check_close(truth, arrays["truth"], "truth source rows")
    check_close(y[test], arrays["edv_observation"], "EDV source rows")
    for filename, digest in setting["input_sha256"].items():
        assert hashlib.sha256((DATA / filename).read_bytes()).hexdigest() == digest
    expected_noise = np.random.default_rng(11).standard_normal((64, 82))
    check_close(expected_noise, arrays["noise_standard_normal"], "paired noise seed")
    maximum_probability_error = 0.0
    max_metric_error = 0.0
    missing_precision = 0
    for record in summary.to_dict("records"):
        mi, gi = MODELS.index(record["emulator"]), GRIDS.index(record["grid"])
        ti = THRESHOLDS.index(record["threshold"])
        tag = f"m{mi}_g{gi}"
        ratio, scale = record["noise_ratio"], record["noise_scale"]
        prob = arrays[f"{tag}_{'edv' if scale == 'EDV SD' else 'emu'}_{ratio:g}"][:, :, ti]
        count = 1 if ratio == 0 else 64
        assert prob.shape == (count, 82)
        assert np.isfinite(prob).all() and np.min(prob) >= 0 and np.max(prob) <= 1
        event = truth > record["threshold"]
        np.testing.assert_array_equal(event, arrays[f"event_{record['threshold']:g}"])
        assert record["n_cases"] == 82 and record["events"] == int(event.sum())
        assert record["noise_draws"] == count
        prediction = arrays[f"{tag}_predictive_mean"]
        sd = arrays[f"{tag}_predictive_sd"]
        grid = arrays[f"{tag}_grid"]
        lower, upper = source["prior_bounds"][record["grid"]]
        check_close(grid, np.linspace(lower, upper, 400), "prior grid")
        train_values = table["a,v"].to_numpy()[train]
        required_limits = (np.min(train_values), np.max(train_values)) if gi == 0 else np.quantile(
            train_values, [.01, .99])
        check_close([lower, upper], required_limits, "training-only prior limits")
        reference_scale = (source["training_edv_sd_mL"] if scale == "EDV SD" else
                           source["model_details"][record["emulator"]]["training_loo_sd_mL"])
        check_close(record["noise_sd_mL"], ratio * reference_scale, "noise scale")
        observed = arrays["edv_observation"][None] + record["noise_sd_mL"] * expected_noise[:count]
        posterior_variance = sd**2 + record["noise_sd_mL"]**2
        likelihood = np.exp(-.5 * ((observed[:, :, None] - prediction)**2 /
                                  posterior_variance + np.log(posterior_variance)) + 100)
        # Rescale by a constant to keep these likelihoods in representable range.
        normalized = likelihood / likelihood.sum(axis=-1, keepdims=True)
        recomputed = normalized[:, :, grid > record["threshold"]].sum(axis=-1)
        error = float(np.max(np.abs(prob - recomputed)))
        maximum_probability_error = max(maximum_probability_error, error)
        check_close(prob, recomputed, "direct likelihood exceedance sum")
        if ratio == 0:
            check_close(normalized[0], arrays[f"{tag}_zero_mass"], "primary posterior masses")
        cases = by_case
        draws = by_draw
        for name in KEY:
            cases = cases[cases[name] == record[name]]
            draws = draws[draws[name] == record[name]]
        assert len(cases) == 82 and len(draws) == count
        cases = cases.set_index("case").loc[test]
        draws = draws.set_index("draw").loc[np.arange(count)]
        check_close(cases.probability_mean, prob.mean(axis=0), "per-case probability mean")
        check_close(cases.probability_noise_p05, np.quantile(prob, .05, axis=0), "probability p05")
        check_close(cases.probability_noise_p95, np.quantile(prob, .95, axis=0), "probability p95")
        values = []
        for draw in range(count):
            p = prob[draw]
            label = p >= .5
            correct = {
                "brier": brier_score_loss(event, p),
                "log_loss": log_loss(event, p, labels=[False, True]),
                "roc_auc": roc_auc_score(event, p), "accuracy": accuracy_score(event, label),
                "balanced_accuracy": balanced_accuracy_score(event, label),
                "sensitivity": recall_score(event, label),
                "specificity": recall_score(~event, ~label),
                "precision": precision_score(event, label, zero_division=np.nan),
                "f1": f1_score(event, label, zero_division=np.nan),
                "tp": int((event & label).sum()), "tn": int((~event & ~label).sum()),
                "fp": int((~event & label).sum()), "fn": int((event & ~label).sum()),
            }
            ece = 0.0
            for b in range(5):
                chosen = (p >= b / 5) & ((p < (b + 1) / 5) if b < 4 else (p <= 1))
                if chosen.sum():
                    ece += chosen.mean() * abs(p[chosen].mean() - event[chosen].mean())
            correct["ece"] = ece
            for name, expected in correct.items():
                actual = draws.loc[draw, name]
                check_close(actual, expected, f"sklearn metric {name}")
                if np.isfinite(actual):
                    max_metric_error = max(max_metric_error, abs(actual - expected))
            missing_precision += int(not np.isfinite(correct["precision"]))
            values.append(correct)
        values = pd.DataFrame(values)
        for name in ("brier", "log_loss", "roc_auc", "accuracy", "balanced_accuracy",
                     "sensitivity", "specificity", "precision", "f1", "ece"):
            check_close(record[f"{name}_mean"], values[name].mean(), name + " mean")
            check_close(record[f"{name}_noise_p05"], values[name].quantile(.05), name + " p05")
            check_close(record[f"{name}_noise_p95"], values[name].quantile(.95), name + " p95")
    for row in reliability.to_dict("records"):
        mi, gi = MODELS.index(row["emulator"]), GRIDS.index(row["grid"])
        ti = THRESHOLDS.index(row["threshold"])
        p = arrays[f"m{mi}_g{gi}_edv_0"][0, :, ti]
        event = truth > row["threshold"]
        chosen = (p >= row["bin_lower"]) & ((p < row["bin_upper"]) if row["bin_upper"] < 1
                                          else (p <= 1))
        assert row["n"] == chosen.sum() and row["event_count"] == event[chosen].sum()
        check_close([row["fraction_CP95_low"], row["fraction_CP95_high"]],
                    cp(int(event[chosen].sum()), int(chosen.sum())), "exact reliability bounds")
    assert reconciliation.n_cases.eq(82).all()
    assert reconciliation.max_case_posterior_mean_abs_error.max() < 1e-11
    assert reconciliation.max_draw_MAE_abs_error.max() < 1e-11
    for key, values in by_case.groupby(KEY):
        assert set(values.case) == set(test), key
    # A separate direct bootstrap verifies the primary Brier and AUC interval.
    resamples = np.random.default_rng(83175).integers(0, 82, size=(5000, 82))
    for model in MODELS:
        row = bootstrap[(bootstrap.emulator == model) & (bootstrap.grid == GRIDS[0]) &
                        (bootstrap.threshold == 1)].iloc[0]
        p = arrays[f"m{MODELS.index(model)}_g0_edv_0"][0, :, 1]
        event = truth > 1
        brier = np.mean((p[resamples] - event[resamples])**2, axis=1)
        # Pair-counting AUC is independent of the rank-sum implementation.
        auc = []
        for ids in resamples:
            positives = p[ids][event[ids]]
            negatives = p[ids][~event[ids]]
            comp = positives[:, None] - negatives[None, :]
            auc.append(np.mean((comp > 0).astype(float) + .5 * (comp == 0)))
        for name, series in (("brier", brier), ("roc_auc", auc)):
            check_close([row[f"{name}_case_boot95_low"], row[f"{name}_case_boot95_high"]],
                        np.quantile(series, [.025, .975]), f"independent bootstrap {name}")
    report = dict(status="PASS", source_cases=82, train_cases=325, distinct_events=3,
                  conditions=108, per_draw_metrics=6156, per_case_means=8856,
                  reliability_bins=60, baseline_rows=12,
                  probability_reconstruction_max_abs_error=maximum_probability_error,
                  sklearn_metric_max_abs_error=max_metric_error,
                  original_posterior_mean_max_abs_error=float(
                      reconciliation.max_case_posterior_mean_abs_error.max()),
                  original_per_draw_MAE_max_abs_error=float(reconciliation.max_draw_MAE_abs_error.max()),
                  primary_bootstrap_replicates_verified=5000,
                  undefined_precision_draw_rows=missing_precision)
    (HERE / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    run()
