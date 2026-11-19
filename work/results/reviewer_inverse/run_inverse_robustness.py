"""Sensitivity of conditional a,v recovery to observation noise and prior support."""
import hashlib
import json
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import scipy
from scipy.linalg import solve_triangular
import sklearn
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[2]
DATA = OUT.parent / "_runtime" / "data" / "fourchamber"
sys.path.insert(0, str(PROJECT / "scripts"))
from exp_revision_realdata import clopper_pearson, kernel_hypers, make_gp

N_TRAIN = 325
N_DRAWS = 64
N_GRID = 400
N_EDGE = 10
SPLIT_SEED = 7
NOISE_SEED = 11
MODELS = ("Full-45 isotropic", "Screened-8 ARD")
GRIDS = {"Training 1st–99th": (0.01, 0.99), "Training range": (0.0, 1.0)}
SCHEDULE = {"EDV SD": (0.0, 0.02, 0.05, 0.10, 0.25, 0.50),
            "Emulator SD": (0.0, 0.5, 1.0, 2.0)}
COLORS = dict(zip(MODELS, ("#12625d", "#984016")))
STYLES = dict(zip(GRIDS, ("-", "--")))


def train_models(X, Z, y, train, names, parameter):
    mi = mutual_info_regression(X[train], y[train], random_state=0)
    selected = list(np.argsort(mi)[::-1][:8])
    if parameter not in selected:
        selected[-1] = parameter
    models = {}
    for model, indices in zip(MODELS, (list(range(X.shape[1])), selected)):
        is_ard = model == MODELS[1]
        gp = make_gp(len(indices), is_ard, restarts=0).fit(Z[train][:, indices], y[train])
        # With the fitted kernel fixed, conditional LOO predictive variance is
        # the reciprocal diagonal of the inverse training covariance.
        precision = np.sum(solve_triangular(gp.L_, np.eye(len(train)), lower=True) ** 2,
                           axis=0)
        loo_sd = y[train].std() / np.sqrt(precision)
        models[model] = (gp, indices, loo_sd.mean(), [names[i] for i in indices])
    return models


def predict_grid(gp, indices, test_inputs, zgrid, parameter):
    query = np.repeat(test_inputs[:, None, indices], len(zgrid), axis=1)
    query[:, :, indices.index(parameter)] = zgrid[None, :]
    mean, sd = np.empty(query.shape[:2]), np.empty(query.shape[:2])
    for start in range(0, len(test_inputs), 8):
        chunk = query[start:start + 8]
        mu, sigma = gp.predict(chunk.reshape(-1, len(indices)), return_std=True)
        mean[start:start + 8], sd[start:start + 8] = mu.reshape(chunk.shape[:2]), sigma.reshape(chunk.shape[:2])
    return mean, sd


def posterior(mean, sd, observed, sigma):
    variance = sd ** 2 + sigma ** 2
    log_mass = -0.5 * ((observed[:, :, None] - mean) ** 2 / variance + np.log(variance))
    mass = np.exp(log_mass - log_mass.max(axis=-1, keepdims=True))
    return mass / mass.sum(axis=-1, keepdims=True)


def posterior_metrics(mass, grid, truth):
    ranked = np.argsort(mass, axis=-1)[:, :, ::-1]
    cum = np.cumsum(np.take_along_axis(mass, ranked, axis=-1), axis=-1)
    covered = {}
    low, high = None, None
    for level in (90, 95):
        cutoff = np.argmax(cum >= level / 100, axis=-1)
        in_set = np.arange(len(grid)) <= cutoff[:, :, None]
        low = np.min(np.where(in_set, ranked, len(grid)), axis=-1)
        high = np.max(np.where(in_set, ranked, -1), axis=-1)
        covered[f"coverage{level}"] = (truth >= grid[low]) & (truth <= grid[high])
    mode = np.argmax(mass, axis=-1)
    estimate = mass @ grid
    return {
        "posterior_mean": estimate,
        "abs_error": np.abs(estimate - truth),
        "signed_error": estimate - truth,
        **covered,
        "interval_width95": grid[high] - grid[low],
        "mode_on_edge": (mode < N_EDGE) | (mode >= len(grid) - N_EDGE),
        "mode_on_endpoint": (mode == 0) | (mode == len(grid) - 1),
        "envelope_touches_endpoint": (low == 0) | (high == len(grid) - 1),
    }


def summarize(key, metrics, midpoint_mae, other, heldout, truth, outside):
    draws, n = metrics["abs_error"].shape
    draw_data = {
        "mae": metrics["abs_error"].mean(axis=1),
        "rmse": np.sqrt((metrics["signed_error"] ** 2).mean(axis=1)),
        "bias": metrics["signed_error"].mean(axis=1),
    }
    draw_data["midpoint_relative_skill"] = 1 - draw_data["mae"] / midpoint_mae
    for metric in ("coverage90", "coverage95", "interval_width95", "mode_on_edge",
                   "mode_on_endpoint", "envelope_touches_endpoint"):
        draw_data[metric] = metrics[metric].mean(axis=1)
    covered = metrics["coverage95"].sum(axis=1)
    cp = [clopper_pearson(int(count), n) for count in covered]
    draw_rows = [dict(**key, draw=j, n_cases=n, coverage95_count=int(covered[j]),
                      coverage95_CP_lo=cp[j][0], coverage95_CP_hi=cp[j][1],
                      **{name: values[j] for name, values in draw_data.items()})
                 for j in range(draws)]
    summary = dict(**key, **other, n_cases=n, n_unique_noise_draws=draws,
                   coverage95_draw0_count=int(covered[0]),
                   coverage95_draw0_CP_lo=cp[0][0], coverage95_draw0_CP_hi=cp[0][1])
    for name, values in draw_data.items():
        summary[f"{name}_mean"] = values.mean()
        summary[f"{name}_draw_p05"], summary[f"{name}_draw_p95"] = np.quantile(values, [0.05, 0.95])
        summary[f"{name}_draw0"] = values[0]
    case_rows = [dict(**key, case=int(case), truth=truth[i], truth_outside_grid=outside[i],
                      **{name: vals[:, i].mean() for name, vals in metrics.items()})
                 for i, case in enumerate(heldout)]
    return summary, draw_rows, case_rows


def plot_results(summary, examples, cases, truth):
    fig, panels = plt.subplots(2, 3, figsize=(13.0, 7.3), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.07, h_pad=0.08, hspace=0.05, wspace=0.04)
    series = (
        (panels[0, 0], "EDV SD", "mae", "MAE of aᵥ", "a  Inverse error"),
        (panels[0, 1], "EDV SD", "coverage95", "Coverage of 95% envelope", "b  Interval coverage"),
        (panels[0, 2], "EDV SD", "mode_on_edge", "Modes in outer 5% of grid", "c  Boundary modes"),
        (panels[1, 0], "Emulator SD", "mae", "MAE of aᵥ", "d  Noise on emulator scale"),
    )
    for ax, scale, metric, ylabel, title in series:
        for (model, grid), rows in summary.loc[summary["noise_scale"] == scale].groupby(
                ["emulator", "grid"], sort=False):
            ratios = rows["noise_ratio"].to_numpy()
            x = ratios * 100 if scale == "EDV SD" else ratios
            ax.plot(x, rows[f"{metric}_mean"], color=COLORS[model], ls=STYLES[grid],
                    marker="o", ms=3.5, lw=1.8)
            ax.fill_between(x, rows[f"{metric}_draw_p05"], rows[f"{metric}_draw_p95"],
                            color=COLORS[model], alpha=0.10, linewidth=0)
        if metric == "coverage95":
            ax.axhline(0.95, color="0.55", linestyle=":", lw=1)
            ax.set_ylim(0.7, 1.0)
        if metric in {"mode_on_edge", "coverage95"}:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1))
        if metric == "mae":
            baseline = summary.loc[summary["grid"] == "Training range", "midpoint_prior_mae"].iloc[0]
            ax.axhline(baseline, color="0.55", ls=":", lw=1)
        ax.set(title=title, xlabel=("Added noise SD (% of training EDV SD)" if scale == "EDV SD"
                                   else "Added noise SD / emulator LOO SD"), ylabel=ylabel)
        ax.grid(axis="y", color="0.91", lw=0.7)

    for i, (ax, case) in enumerate(zip(panels[1, 1:], cases)):
        for (model, grid), (grid_values, density) in examples[case].items():
            ax.plot(grid_values, density, color=COLORS[model], ls=STYLES[grid], lw=1.8)
        ax.axvline(truth[case], color="0.25", ls=":", lw=1)
        ax.set(title=f"{'ef'[i]}  Posterior, case {case}", xlabel="aᵥ",
               ylabel="Posterior density")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="0.91", lw=0.7)
    legend = [Line2D([0], [0], color=color, label=model, lw=2) for model, color in COLORS.items()]
    legend += [Line2D([0], [0], color="0.25", ls=style, label=grid, lw=2)
               for grid, style in STYLES.items()]
    fig.legend(handles=legend, loc="outside lower center", ncols=4, frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"figure9_inverse_robustness.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    parameters = pd.read_csv(DATA / "parameters.csv")
    outputs = pd.read_csv(DATA / "outputs.csv")
    X, y = parameters.to_numpy(dtype=float), outputs["EDV,lv"].to_numpy(dtype=float)
    if X.shape != (407, 45) or y.shape != (407,) or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Unexpected Four-Chamber input data")
    train_test = np.random.default_rng(SPLIT_SEED).permutation(len(X))
    test, train = train_test[:len(X) - N_TRAIN], train_test[len(X) - N_TRAIN:]
    variable = list(parameters.columns).index("a,v")
    truth = X[test, variable]
    ranges = {name: np.quantile(X[train, variable], levels) for name, levels in GRIDS.items()}
    # Repeat the first archived holdout case, then show the smallest row ID
    # with truth outside the training range (or percentile grid if necessary).
    range_min, range_max = ranges["Training range"]
    escaped = test[(truth < range_min) | (truth > range_max)]
    percentile_min, percentile_max = ranges["Training 1st–99th"]
    if len(escaped) == 0:
        escaped = test[(truth < percentile_min) | (truth > percentile_max)]
    case_ids = [int(test[0]), int(min(escaped)) if len(escaped) else int(test[1])]
    example_idx = {case: int(np.flatnonzero(test == case)[0]) for case in case_ids}
    example_truth = {case: truth[idx] for case, idx in example_idx.items()}
    examples = {case: {} for case in case_ids}

    norms = StandardScaler().fit(X[train])
    Z = norms.transform(X)
    zdraw = np.random.default_rng(NOISE_SEED).standard_normal((N_DRAWS, len(test)))
    ysd = y[train].std()
    train_mean_mae = np.mean(np.abs(truth - X[train, variable].mean()))
    summaries, draws, cases = [], [], []
    configs = {}
    with threadpool_limits(limits=1):
        models = train_models(X, Z, y, train, list(parameters.columns), variable)
        for model, (gp, indices, emulator_sd, cols) in models.items():
            holdout_sd = gp.predict(Z[test][:, indices], return_std=True)[1].mean()
            configs[model] = dict(training_loo_sd_mL=emulator_sd, at_true_holdout_inputs_sd_mL=holdout_sd,
                                  retained_inputs=cols, kernel=kernel_hypers(gp))
            print(f"{model}: training LOO SD {emulator_sd:.6f} mL, held-out diagnostic SD {holdout_sd:.6f} mL",
                  flush=True)
            for grid_name, (low, high) in ranges.items():
                grid = np.linspace(low, high, N_GRID)
                zgrid = (grid - norms.mean_[variable]) / norms.scale_[variable]
                mean, sd = predict_grid(gp, indices, Z[test], zgrid, variable)
                outside = (truth < low) | (truth > high)
                midpoint_mae = np.mean(np.abs(truth - (low + high) / 2))
                reference_values = dict(grid_lower=low, grid_upper=high,
                                        prior_uniform95_width=0.95 * (high - low),
                                        midpoint_prior_mae=midpoint_mae, training_mean_prior_mae=train_mean_mae,
                                        truth_outside_grid_count=int(outside.sum()))
                noiseless = posterior(mean, sd, y[test][None], 0.0)
                for case, idx in example_idx.items():
                    density = noiseless[0, idx] / (grid[1] - grid[0])
                    examples[case][model, grid_name] = grid, density
                for scale, ratios in SCHEDULE.items():
                    for ratio in ratios:
                        sigma = ratio * (ysd if scale == "EDV SD" else emulator_sd)
                        mass = (posterior(mean, sd, y[test][None] + sigma * zdraw, sigma)
                                if ratio else noiseless)
                        key = dict(emulator=model, grid=grid_name, noise_scale=scale,
                                   noise_ratio=ratio, noise_sd_mL=sigma,
                                   noise_over_emulator_loo_sd=sigma / emulator_sd,
                                   noise_over_training_edv_sd=sigma / ysd)
                        metrics = posterior_metrics(mass, grid, truth)
                        condition, drawn, case_summary = summarize(
                            key, metrics, midpoint_mae, reference_values, test, truth, outside)
                        summaries.append(condition)
                        draws.extend(drawn)
                        cases.extend(case_summary)
                        print(f"{model}, {grid_name}, {scale} {ratio:g}, sigma {sigma:.3f}: "
                              f"MAE {condition['mae_mean']:.4f}, coverage {condition['coverage95_mean']:.1%}",
                              flush=True)

    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / "inverse_robustness_summary.csv", index=False)
    pd.DataFrame(draws).to_csv(OUT / "inverse_robustness_by_draw.csv", index=False)
    pd.DataFrame(cases).to_csv(OUT / "inverse_robustness_by_case.csv", index=False)
    meta = dict(train_ids=train.tolist(), holdout_ids=test.tolist(), split_seed=SPLIT_SEED,
                noise_seed=NOISE_SEED, n_draws=N_DRAWS, n_grid=N_GRID, edge_points_per_end=N_EDGE,
                training_edv_sd_mL=ysd, prior_bounds={g: limits.tolist() for g, limits in ranges.items()},
                example_case_ids=case_ids, model_details=configs, software=dict(
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    pandas=pd.__version__, sklearn=sklearn.__version__, matplotlib=matplotlib.__version__),
                input_sha256={name: hashlib.sha256((DATA / name).read_bytes()).hexdigest()
                              for name in ("parameters.csv", "outputs.csv")})
    (OUT / "inverse_robustness_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    plot_results(summary, examples, case_ids, example_truth)


if __name__ == "__main__":
    main()
