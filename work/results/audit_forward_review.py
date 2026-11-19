"""Audit a committed forward-review run and render dimensionality and coverage plots."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


ROOT = Path(__file__).resolve().parent
K_VALUES = [4, 8, 16, 24, 32, 45]
Z95 = 1.959963985


def verify_tables(directory):
    folds = pd.read_csv(directory / "cv_by_fold.csv")
    predictions = pd.read_csv(directory / "held_out_predictions.csv")
    tuning = pd.read_csv(directory / "tuned_tree_settings.csv")
    kernels = pd.read_csv(directory / "gp_hyperparameters.csv")
    ranks = pd.read_csv(directory / "mi_ranks_by_fold.csv")
    events = pd.read_csv(directory / "warnings_by_fit.csv")
    coverage = pd.read_csv(directory / "coverage_by_fold.csv")
    units = folds["unit"].unique()
    assert len(units) in (5, 15)
    repeats = len(units) // 5
    assert set(units) == {f"r{rep}f{fold}" for rep in range(repeats) for fold in range(5)}
    fcount, pcount = len(units), 407 * repeats
    assert len(folds) == fcount * 25 and not folds.duplicated(["unit", "model"]).any()
    assert len(tuning) == fcount * 4 and not tuning.duplicated(["unit", "model"]).any()
    assert len(kernels) == fcount * 2 * sum(K_VALUES)
    assert len(ranks) == fcount * 45
    assert len(predictions) == pcount * 25 and not predictions.duplicated(["rep", "model", "case"]).any()
    assert len(coverage) == fcount * 14 * 6
    assert (kernels["optimizer_starts"] == 4).all()
    assert set(tuning["candidates"]) == {6, 12}
    assert (tuning["inner_folds"] == 3).all()
    assert set(kernels["k"]) == set(K_VALUES)
    assert np.isfinite(folds[["RMSE", "MAE", "R2", "secs"]]).all().all()
    data = ROOT / "_runtime" / "data" / "fourchamber"
    truth = pd.read_csv(data / "outputs.csv")["EDV,lv"].to_numpy()
    np.testing.assert_allclose(predictions["truth"], truth[predictions["case"]], atol=2e-12, rtol=1e-11)
    expected_splits = {
        f"r{rep}f{fold}": test.tolist()
        for rep in range(repeats)
        for fold, (_, test) in enumerate(KFold(n_splits=5, shuffle=True, random_state=42 + rep).split(truth))
    }

    fold_index = folds.set_index(["unit", "model"])
    nominal = coverage[coverage["nominal"] == 0.95].set_index(["unit", "model"])
    ranking_by_unit = {unit: group.sort_values("rank")["input"].tolist()
                       for unit, group in ranks.groupby("unit")}
    for (unit, model), fit in kernels.groupby(["unit", "model"], sort=False):
        k = fit["k"].iloc[0]
        assert len(fit) == k and fit["input"].is_unique
        if k != 45:
            assert fit["input"].tolist() == ranking_by_unit[unit][:k]
        for field, low, high in (("length_scale", 0.01, 1e5), ("const", 0.001, 1000), ("noise_var", 1e-8, 10)):
            assert fit[field].between(low * (1 - 1e-10), high * (1 + 1e-10)).all()
        if "GP-iso" in model:
            assert fit["length_scale"].nunique() == 1

    for _, subset in predictions.groupby(["rep", "model"]):
        assert sorted(subset["case"].tolist()) == list(range(407))
    for (unit, model), pred in predictions.groupby(["unit", "model"]):
        row = fold_index.loc[unit, model]
        assert len(pred) == row["test_n"]
        assert sorted(pred["case"].tolist()) == expected_splits[unit]
        err = pred["truth"] - pred["mean"]
        r2 = 1 - (err**2).sum() / ((pred["truth"] - pred["truth"].mean())**2).sum()
        np.testing.assert_allclose(
            [np.sqrt((err**2).mean()), err.abs().mean(), r2],
            [row["RMSE"], row["MAE"], row["R2"]], atol=2e-12, rtol=1e-11,
        )
        if pred["sd"].notna().all():
            deltas = Z95 * pred["sd"]
            lower, upper = pred["mean"] - deltas, pred["mean"] + deltas
            covered = int(pred["truth"].between(lower, upper).sum())
            expected = nominal.loc[unit, model]
            assert covered == expected["n_covered"]
            assert covered == pred["covered95"].sum()
            np.testing.assert_allclose(lower, pred["lower95"], atol=2e-12, rtol=1e-11)
            np.testing.assert_allclose(upper, pred["upper95"], atol=2e-12, rtol=1e-11)
            np.testing.assert_allclose(
                [covered / len(pred), 2 * deltas.mean()], [row["Cov95"], row["Width95"]],
                atol=2e-12, rtol=1e-11,
            )
    print(f"Verified {fcount} outer folds, {len(folds)} fold/model metrics, {len(predictions)} held-out "
          f"rows, {len(tuning)} tuning rows, {len(kernels)} kernel rows, and {len(coverage)} coverage rows.")
    if not events.empty:
        fail = events["message"].str.contains("failed to converge", case=False, regex=False)
        print(f"Logged {len(events)} fit warnings, including {fail.sum()} optimizer failure messages.")
        if fail.any():
            print(events.loc[fail, ["unit", "model", "message"]].to_string(index=False))
    assert len(events.merge(folds[["unit", "model"]], on=["unit", "model"])) == len(events)


def render_figure(directory):
    summary = pd.read_csv(directory / "cv_summary_all_repeats.csv")
    cover = pd.read_csv(directory / "coverage_summary.csv")
    number_of_folds = summary["folds"].iloc[0]
    palette = ("#0072B2", "#D55E00", "#009E73", "#6A63A4")

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42,
        "figure.dpi": 150, "savefig.dpi": 450,
    })
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.65), layout="constrained")
    for kind, name, color, marker in [("iso", "Isotropic", palette[0], "o"), ("ARD", "ARD", palette[1], "s")]:
        rows = summary[summary["model"].str.startswith(f"GP-{kind} ")].sort_values("k")
        x, mean, sd = [rows[column].to_numpy() for column in ["k", "RMSE_mean", "RMSE_std"]]
        axes[0].plot(x, mean, color=color, marker=marker, linewidth=1.7, markersize=4, label=name)
        axes[0].fill_between(x, mean - sd, mean + sd, color=color, alpha=0.14, edgecolor="none")
    axes[0].set(
        xlabel="Retained inputs", ylabel="RMSE (mL)", xticks=K_VALUES,
        title="A   Effect of input count and kernel",
    )
    axes[0].legend(loc="upper right", frameon=False, title="Matérn 5/2 · ±1 fold SD")

    models = [
        ("GP-iso [k=45]", "Isotropic GP, 45", palette[0], "o"),
        ("GP-ARD [k=45]", "ARD GP, 45", palette[1], "s"),
        ("GP-ARD [k=8]", "ARD GP, 8", palette[2], "^"),
        ("BayesianRidge [all45]", "Bayesian ridge, 45", palette[3], "D"),
    ]
    axes[1].plot([50, 100], [50, 100], "--", color="0.55", linewidth=1.1, label="Nominal")
    for model, name, color, marker in models:
        rows = cover[cover["model"] == model].sort_values("nominal")
        axes[1].plot(rows["nominal"] * 100, rows["fold_mean_coverage"] * 100,
                     color=color, marker=marker, linewidth=1.5, markersize=3.5, label=name)
    minimum = cover.loc[cover["model"].isin([row[0] for row in models]), "fold_mean_coverage"].min()
    axes[1].set(
        xlabel="Nominal interval coverage (%)", ylabel="Observed coverage (%)",
        xlim=(47, 101), ylim=(min(45, 100 * minimum - 3), 101), title="B   Held-out interval coverage",
    )
    axes[1].legend(loc="lower right", frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", color="0.91", linewidth=0.7)
        ax.set_axisbelow(True)
    fig.suptitle(f"Left ventricular end-diastolic volume · {number_of_folds} outer folds", fontsize=10.5)
    fig.savefig(directory / "forward_dimensionality_and_coverage.png")
    fig.savefig(directory / "forward_dimensionality_and_coverage.pdf")
    plt.close(fig)


def compare_optimizer_starts(directory):
    paper = pd.read_csv(ROOT / "revision_forward_cv" / "A_cv_long.csv")
    current = pd.read_csv(directory / "cv_by_fold.csv")
    fields = ["RMSE", "MAE", "R2", "Cov95", "Width95"]
    columns = ["unit", "model", *fields]
    paper = paper.loc[paper["model"].str.startswith("GP-"), columns]
    current = current.loc[(current["rep"] == 0) & current["model"].str.startswith("GP-"), columns]
    changes = paper.merge(current, on=["unit", "model"], suffixes=("_1_start", "_4_starts"), validate="1:1")
    assert len(changes) == 15
    for field in fields:
        changes[f"{field}_change"] = changes[f"{field}_4_starts"] - changes[f"{field}_1_start"]
    changes.to_csv(directory / "single_start_vs_multi_start_seed42.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    directory = args.results.resolve()
    if ROOT not in directory.parents:
        parser.error("results must be below work/results")
    verify_tables(directory)
    compare_optimizer_starts(directory)
    render_figure(directory)
    summary = pd.read_csv(directory / "cv_summary_all_repeats.csv")
    kinds = ["model", "k", "folds", "RMSE_mean", "RMSE_std", "MAE_mean", "R2_mean",
             "Cov95_mean", "Width95_mean"]
    print(summary[kinds].sort_values("RMSE_mean").to_string(index=False, float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    main()
