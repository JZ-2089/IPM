"""Check saved paper results and render the compact manuscript figure without retraining."""

import csv
import json
from pathlib import Path
from statistics import fmean, stdev

import matplotlib
import numpy as np

from run_annulus_fd import (FIT_SEEDS, METRICS, MODELS, R_IN, R_OUT, U_IN, U_OUT,
                            domain, plot_example, vector_rmse)


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def direct_stencil(grid, center, h):
    y, x = np.nonzero(center)
    xx = (grid[y, x - 1] - 2 * grid[y, x] + grid[y, x + 1]) / h**2
    yy = (grid[y - 1, x] - 2 * grid[y, x] + grid[y + 1, x]) / h**2
    xy = (grid[y + 1, x + 1] + grid[y - 1, x - 1] -
          grid[y + 1, x - 1] - grid[y - 1, x + 1]) / (4 * h**2)
    rx = 2.2 * xx[:, 0] + 0.6 * yy[:, 0] + 1.6 * xy[:, 1]
    ry = 0.6 * xx[:, 1] + 2.2 * yy[:, 1] + 1.6 * xy[:, 0]
    return float(np.mean(rx**2 + ry**2))


def verify():
    root = Path(__file__).resolve().parent
    folder = root / "paper"
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    predictions = np.load(folder / "fields.npz")
    mesh = domain()
    np.testing.assert_array_equal(predictions["mask"], mesh.mask)
    np.testing.assert_array_equal(predictions["xy"], mesh.point)
    np.testing.assert_array_equal(predictions["interior"], mesh.interior)
    truth = predictions["truth"]
    np.testing.assert_array_equal(truth, mesh.truth)
    center = np.zeros_like(mesh.mask)
    center[mesh.mask] = mesh.interior
    grid = np.full((*mesh.mask.shape, 2), np.nan)
    grid[mesh.mask] = truth
    np.testing.assert_allclose(direct_stencil(grid, center, mesh.spacing),
                               settings["truth_fd_residual_mse"], rtol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(mesh.boundary_truth[:64], axis=1), U_IN, rtol=1e-13)
    np.testing.assert_allclose(np.linalg.norm(mesh.boundary_truth[64:], axis=1), U_OUT, rtol=1e-13)
    a = (U_OUT * R_OUT - U_IN * R_IN) / (R_OUT**2 - R_IN**2)
    b = U_IN * R_IN - a * R_IN**2
    np.testing.assert_allclose(np.linalg.norm(truth, axis=1),
                               a * np.linalg.norm(mesh.point, axis=1) +
                               b / np.linalg.norm(mesh.point, axis=1), rtol=1e-13)

    samples = csv_rows(folder / "noisy_observations.csv")
    assert len(samples) == 600
    fits = csv_rows(folder / "fit_metrics.csv")
    weights = csv_rows(folder / "weight_selection.csv")
    assert len(fits) == 120
    assert len(weights) == 80
    unique_keys = set(predictions.files) - {"xy", "mask", "interior", "truth"}
    assert len(unique_keys) == len(fits)
    for draw in range(10):
        sites = [r for r in samples if int(r["draw"]) == draw]
        assert len({int(r["mask_index"]) for r in sites}) == 60
        assert [r["split"] for r in sites] == ["fit"] * 45 + ["validation"] * 15
        for row in sites:
            index = int(row["mask_index"])
            assert mesh.interior[index]
            np.testing.assert_allclose(mesh.point[index], [float(row[k]) for k in ("x", "y")])
            supplied_noise = np.array([float(row[k]) for k in ("noise_x", "noise_y")])
            observed = np.array([float(row[k]) for k in ("observed_ux", "observed_uy")])
            np.testing.assert_allclose(observed, truth[index] + supplied_noise, rtol=1e-13)
        for model in ("smoothness", "equilibrium"):
            trials = [r for r in weights if int(r["draw"]) == draw and r["model"] == model]
            assert len(trials) == 4
            winner = min(trials, key=lambda r: (float(r["validation_rmse"]), float(r["weight"])))
            assert [r for r in trials if r["selected"] == "True"] == [winner]
            results = [r for r in fits if int(r["draw"]) == draw and r["model"] == model]
            assert len(results) == 3
            assert all(float(r["regularization_weight"]) == float(winner["weight"]) for r in results)
    for record in fits:
        draw, model = int(record["draw"]), record["model"]
        seed = record["init_seed"] or "fixed"
        key = f"draw{draw:02d}_{model}_{seed}"
        unique_keys.remove(key)
        field = predictions[key]
        assert field.shape == truth.shape
        assert np.isfinite(field).all()
        grid[mesh.mask] = field
        np.testing.assert_allclose(float(record["fd_residual_mse"]),
                                   direct_stencil(grid, center, mesh.spacing), rtol=1e-11, atol=1e-14)
        for region, subset in (("all", slice(None)), ("interior", mesh.interior),
                               ("boundary", ~mesh.interior)):
            error = vector_rmse(field[subset] - truth[subset])
            relative = 100 * error / vector_rmse(truth[subset])
            np.testing.assert_allclose(float(record[f"rmse_{region}"]), error)
            np.testing.assert_allclose(float(record[f"relative_{region}_pct"]), relative)
    assert not unique_keys
    aggregate = csv_rows(folder / "summary.csv")
    for row in aggregate:
        selected = [r for r in fits if r["model"] == row["model"]]
        for metric in METRICS:
            average_by_draw = [fmean(float(r[metric]) for r in selected if int(r["draw"]) == i)
                               for i in range(10)]
            np.testing.assert_allclose(float(row[f"{metric}_mean"]), fmean(average_by_draw))
            np.testing.assert_allclose(float(row[f"{metric}_sd"]), stdev(average_by_draw))

    plot_example(folder / "annulus_manuscript.png", mesh, predictions, samples, FIT_SEEDS[0],
                 compact=True)
    print("Verified 120 saved fields, 600 observations, 80 tuning candidates, all regional "
          "RMSEs and aggregate SDs, and independently recalculated stencil residuals.")
    print(f"Compact Figure written from prespecified draw 0 and seed {FIT_SEEDS[0]} "
          f"with Matplotlib {matplotlib.__version__}. Models: {', '.join(MODELS)}.")


if __name__ == "__main__":
    verify()
