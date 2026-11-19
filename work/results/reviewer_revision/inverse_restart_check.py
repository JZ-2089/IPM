"""Compare four-start inverse GP fits with the completed one-start analysis."""

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
spec = importlib.util.spec_from_file_location(
    "inverse_protocol", RESULTS / "reviewer_inverse/run_inverse_robustness.py"
)
protocol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(protocol)


def main():
    out = HERE / "final_audit"
    out.mkdir(exist_ok=True)
    data = RESULTS / "_runtime/data/fourchamber"
    parameters = pd.read_csv(data / "parameters.csv")
    x = parameters.to_numpy(float)
    y = pd.read_csv(data / "outputs.csv")["EDV,lv"].to_numpy(float)
    meta = json.loads((RESULTS / "reviewer_inverse/inverse_robustness_metadata.json").read_text())
    train, test = np.array(meta["train_ids"]), np.array(meta["holdout_ids"])
    variable = list(parameters).index("a,v")
    truth = x[test, variable]
    scaler = StandardScaler().fit(x[train])
    z = scaler.transform(x)
    zdraw = np.random.default_rng(11).standard_normal((64, len(test)))
    original = pd.read_csv(RESULTS / "reviewer_inverse/inverse_robustness_summary.csv")
    fits, checks, messages, hypers = [], [], [], []
    with threadpool_limits(limits=1):
        for label in protocol.MODELS:
            labels = meta["model_details"][label]["retained_inputs"]
            columns = [list(parameters).index(name) for name in labels]
            ard = label == protocol.MODELS[1]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                gp = protocol.make_gp(len(columns), ard, 3).fit(z[train][:, columns], y[train])
            for warning in caught:
                messages.append(dict(emulator=label, category=warning.category.__name__, message=str(warning.message)))
            h = protocol.kernel_hypers(gp)
            precision = np.sum(solve_triangular(gp.L_, np.eye(len(train)), lower=True) ** 2, axis=0)
            loo_sd = (y[train].std() / np.sqrt(precision)).mean()
            fits.append(dict(emulator=label, optimizer_starts=4,
                             log_marginal_likelihood=gp.log_marginal_likelihood_value_,
                             constant=h["const"], noise_variance=h["noise"], training_loo_sd_mL=loo_sd))
            for index, length in enumerate(h["ls"]):
                hypers.append(dict(emulator=label, input=labels[index] if ard else "(isotropic)",
                                   length_scale=length, constant=h["const"], noise_variance=h["noise"]))
            for grid_label, limits in meta["prior_bounds"].items():
                grid = np.linspace(*limits, 400)
                mean, sd = protocol.predict_grid(gp, columns, z[test],
                                                (grid - scaler.mean_[variable]) / scaler.scale_[variable], variable)
                for noise_label, ratios in protocol.SCHEDULE.items():
                    for ratio in ratios:
                        sigma = ratio * (y[train].std() if noise_label == "EDV SD" else loo_sd)
                        observed = y[test][None, :] + sigma * (zdraw if ratio else zdraw[:1])
                        mass = protocol.posterior(mean, sd, observed, sigma)
                        metrics = protocol.posterior_metrics(mass, grid, truth)
                        previous = original[
                            (original.emulator == label) & (original.grid == grid_label)
                            & (original.noise_scale == noise_label) & (original.noise_ratio == ratio)
                        ]
                        assert len(previous) == 1
                        old = previous.iloc[0]
                        row = dict(emulator=label, grid=grid_label, noise_scale=noise_label, noise_ratio=ratio)
                        derived = {
                            "mae_mean": metrics["abs_error"].mean(),
                            "coverage95_mean": metrics["coverage95"].mean(),
                            "interval_width95_mean": metrics["interval_width95"].mean(),
                            "mode_on_edge_mean": metrics["mode_on_edge"].mean(),
                            "noise_sd_mL": sigma,
                        }
                        for field, value in derived.items():
                            row[field + "_four_start"] = value
                            row[field + "_delta"] = value - old[field]
                        checks.append(row)
    pd.DataFrame(fits).to_csv(out / "inverse_four_start_fits.csv", index=False)
    pd.DataFrame(hypers).to_csv(out / "inverse_four_start_hyperparameters.csv", index=False)
    pd.DataFrame(messages, columns=["emulator", "category", "message"]).to_csv(out / "inverse_four_start_warnings.csv", index=False)
    comparison = pd.DataFrame(checks)
    assert len(comparison) == 40
    comparison.to_csv(out / "inverse_four_start_comparison.csv", index=False)
    maxima = {field: float(comparison[field + "_delta"].abs().max())
              for field in ("mae_mean", "coverage95_mean", "interval_width95_mean", "mode_on_edge_mean", "noise_sd_mL")}
    report = dict(optimizer_starts=4, models=2, schedule_rows=40, maximum_absolute_changes=maxima,
                  warnings=len(messages), settings="Same 325/82 split, three added restarts, random_state=0")
    (out / "inverse_four_start_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
