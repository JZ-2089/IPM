"""Controlled reconstruction from noisy observations of an analytic elastic annulus."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from scipy.ndimage import binary_erosion
from scipy.interpolate import RBFInterpolator
from scipy.stats import t
import torch
from torch import nn


GRID = 48
R_IN, R_OUT = 0.42, 0.86
U_IN, U_OUT = 0.085, 0.01
LAME_LAMBDA, LAME_MU = 1.0, 0.6
BOUNDARY_POINTS_PER_CIRCLE = 64
N_FIT, N_VALIDATION = 45, 15
NOISE_FRACTION = 0.10
WEIGHTS = (1e-6, 1e-5, 1e-4, 1e-3)
WIDTH = 64
LR, LR_MIN = 0.003, 0.0003
DRAW_SEEDS = tuple(range(43150, 43160))
FIT_SEEDS = (60320, 60321, 60322)
TUNING_SEED = 71808
MODELS = ("zero", "tps_45", "tps_45_bc", "data_bc", "smoothness", "equilibrium")
LABELS = ("Zero", "TPS (45)", "TPS (45 + BC)", "Data + BC", "Laplacian", "FD equilibrium")
METRICS = ("rmse_all", "rmse_interior", "rmse_boundary", "relative_all_pct",
           "relative_interior_pct", "relative_boundary_pct",
           "fd_residual_mse", "dirichlet_site_rmse", "wall_seconds")


def analytic_u(xy):
    """The zero-body-force radial plane-strain solution u_r(r) = A*r + B/r."""
    a = (U_OUT * R_OUT - U_IN * R_IN) / (R_OUT**2 - R_IN**2)
    b = U_IN * R_IN - a * R_IN**2
    radius_sq = (xy**2).sum(axis=-1)
    return xy * (a + b / radius_sq)[..., None]


@dataclass
class Domain:
    point: np.ndarray
    mask: np.ndarray
    boundary_site: np.ndarray
    interior: np.ndarray
    stencil: np.ndarray
    truth: np.ndarray
    boundary_truth: np.ndarray
    spacing: float


def domain():
    axis = np.linspace(-1, 1, GRID)
    x, y = np.meshgrid(axis, axis)
    radius = np.hypot(x, y)
    mask = (R_IN <= radius) & (radius <= R_OUT)
    interior_mask = binary_erosion(mask, structure=np.ones((3, 3)))
    assert (int(mask.sum()), int(interior_mask.sum())) == (972, 732)
    yid, xid = np.nonzero(interior_mask)
    packed_index = np.full(mask.shape, -1, dtype=int)
    packed_index[mask] = np.arange(mask.sum())
    stencil = np.column_stack([packed_index[yid + dy, xid + dx]
                              for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    assert (stencil >= 0).all()
    phase = 2 * np.pi * np.arange(BOUNDARY_POINTS_PER_CIRCLE) / BOUNDARY_POINTS_PER_CIRCLE
    directions = np.column_stack((np.cos(phase), np.sin(phase)))
    boundary_site = np.vstack((R_IN * directions, R_OUT * directions))
    point = np.column_stack((x[mask], y[mask]))
    return Domain(point, mask, boundary_site, interior_mask[mask], stencil,
                  analytic_u(point), analytic_u(boundary_site), axis[1] - axis[0])


def fd_terms(displacement, stencil, spacing):
    sw, s, se, w, c, e, nw, n, ne = (
        displacement[stencil[:, index]] for index in range(9)
    )
    dxx = (e - 2 * c + w) / spacing**2
    dyy = (n - 2 * c + s) / spacing**2
    dxy = (ne - nw - se + sw) / (4 * spacing**2)
    return dxx, dyy, dxy


def residual_components(dxx, dyy, dxy):
    vx = (LAME_LAMBDA + 2 * LAME_MU) * dxx[:, 0] + LAME_MU * dyy[:, 0] + (
        LAME_LAMBDA + LAME_MU) * dxy[:, 1]
    vy = LAME_MU * dxx[:, 1] + (LAME_LAMBDA + 2 * LAME_MU) * dyy[:, 1] + (
        LAME_LAMBDA + LAME_MU) * dxy[:, 0]
    return vx, vy


def vector_rmse(error):
    return float(np.sqrt(np.mean(np.sum(error**2, axis=-1))))


def estimate_metrics(values, boundary_values, mesh):
    data = {}
    for region, mask in (("all", slice(None)), ("interior", mesh.interior),
                         ("boundary", ~mesh.interior)):
        rmse = vector_rmse(values[mask] - mesh.truth[mask])
        data[f"rmse_{region}"] = rmse
        data[f"relative_{region}_pct"] = 100 * rmse / vector_rmse(mesh.truth[mask])
    rx, ry = residual_components(*fd_terms(values, mesh.stencil, mesh.spacing))
    data["fd_residual_mse"] = float(np.mean(rx**2 + ry**2))
    data["dirichlet_site_rmse"] = vector_rmse(boundary_values - mesh.boundary_truth)
    return data


def mse(error):
    return error.square().sum(dim=-1).mean()


def train(mesh, fit_ids, observed, model, weight, seed, epochs):
    start = time.perf_counter()
    torch.manual_seed(seed)
    mlp = nn.Sequential(nn.Linear(2, WIDTH), nn.Tanh(), nn.Linear(WIDTH, WIDTH),
                        nn.Tanh(), nn.Linear(WIDTH, 2))
    optimizer = torch.optim.Adam(mlp.parameters(), lr=LR)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=LR_MIN)
    points = torch.tensor(np.vstack([mesh.point, mesh.boundary_site]), dtype=torch.float32)
    n_grid = len(mesh.point)
    fit = torch.tensor(fit_ids, dtype=torch.long)
    fit_observation = torch.tensor(observed[:N_FIT] / U_IN, dtype=torch.float32)
    boundary = torch.tensor(mesh.boundary_truth / U_IN, dtype=torch.float32)
    stencil = torch.tensor(mesh.stencil, dtype=torch.long)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        if model == "data_bc":
            batch = mlp(torch.cat([points[fit], points[n_grid:]]))
            loss = mse(batch[:N_FIT] - fit_observation) + mse(batch[N_FIT:] - boundary)
        else:
            result = mlp(points)
            displacement, boundary_prediction = result[:n_grid], result[n_grid:]
            loss = mse(displacement[fit] - fit_observation) + mse(boundary_prediction - boundary)
            dxx, dyy, dxy = fd_terms(displacement, stencil, mesh.spacing)
            if model == "smoothness":
                penalty = mse(dxx + dyy)
            else:
                rx, ry = residual_components(dxx, dyy, dxy)
                penalty = (rx.square() + ry.square()).mean()
            loss = loss + weight * penalty
        loss.backward()
        optimizer.step()
        decay.step()
    with torch.no_grad():
        pred = mlp(points).numpy().astype(np.float64) * U_IN
    if not np.isfinite(pred).all():
        raise RuntimeError(f"Non-finite predictions for {model}, seed={seed}, weight={weight}")
    return pred[:n_grid], pred[n_grid:], time.perf_counter() - start


def evaluate_draw(task):
    draw, draw_seed, fit_seeds, epochs = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    mesh = domain()
    rng = np.random.default_rng(draw_seed)
    ids = rng.choice(np.flatnonzero(mesh.interior), N_FIT + N_VALIDATION, replace=False)
    noise_component_sd = NOISE_FRACTION * vector_rmse(mesh.truth)
    noise = rng.normal(0, noise_component_sd, size=(len(ids), 2))
    observed = mesh.truth[ids] + noise
    validation_ids = ids[N_FIT:]
    fit_ids = ids[:N_FIT]
    trial_rows = []
    chosen = {}
    for model in ("smoothness", "equilibrium"):
        trials = []
        for weight in WEIGHTS:
            field, _, seconds = train(mesh, fit_ids, observed, model, weight, TUNING_SEED, epochs)
            validation_rmse = vector_rmse(field[validation_ids] - observed[N_FIT:])
            trials.append((validation_rmse, weight))
            trial_rows.append({"draw": draw, "draw_seed": draw_seed, "model": model,
                               "tuning_seed": TUNING_SEED, "weight": weight,
                               "validation_rmse": validation_rmse, "wall_seconds": seconds})
        chosen[model] = min(trials)[1]
    for row in trial_rows:
        row["selected"] = row["weight"] == chosen[row["model"]]

    rows, arrays = [], {}

    def record(model, field, boundary, seconds, init=None, penalty=None):
        metrics = estimate_metrics(field, boundary, mesh)
        metrics["wall_seconds"] = seconds
        rows.append({"draw": draw, "draw_seed": draw_seed, "model": model,
                     "init_seed": init, "regularization_weight": penalty, **metrics})
        arrays[f"draw{draw:02d}_{model}_{init if init is not None else 'fixed'}"] = field

    record("zero", np.zeros_like(mesh.truth), np.zeros_like(mesh.boundary_truth), 0.0)
    for model, use_boundary in (("tps_45", False), ("tps_45_bc", True)):
        start = time.perf_counter()
        coords = mesh.point[fit_ids]
        outcomes = observed[:N_FIT]
        if use_boundary:
            coords = np.vstack([coords, mesh.boundary_site])
            outcomes = np.vstack([outcomes, mesh.boundary_truth])
        tps = RBFInterpolator(coords, outcomes, kernel="thin_plate_spline", smoothing=0.0,
                              degree=1)
        values = tps(mesh.point)
        site = tps(mesh.boundary_site)
        record(model, values, site, time.perf_counter() - start)
    for model in ("data_bc", "smoothness", "equilibrium"):
        for seed in fit_seeds:
            weight = chosen.get(model, 0.0)
            field, boundary, seconds = train(mesh, fit_ids, observed, model, weight, seed, epochs)
            record(model, field, boundary, seconds, seed, weight)
    sample_rows = [
        {"draw": draw, "draw_seed": draw_seed, "split": "fit" if i < N_FIT else "validation",
         "mask_index": index, "x": mesh.point[index, 0], "y": mesh.point[index, 1],
         "noise_x": noise[i, 0], "noise_y": noise[i, 1],
         "observed_ux": observed[i, 0], "observed_uy": observed[i, 1]}
        for i, index in enumerate(ids)
    ]
    return rows, trial_rows, sample_rows, arrays


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, draws):
    by_draw = []
    across = []
    paired = []
    for draw in range(draws):
        for model in MODELS:
            records = [r for r in rows if r["draw"] == draw and r["model"] == model]
            by_draw.append({"draw": draw, "model": model, "initializations": len(records),
                            "regularization_weight": records[0]["regularization_weight"],
                            **{key: np.mean([r[key] for r in records]) for key in METRICS}})
    for model in MODELS:
        per_draw = [r for r in by_draw if r["model"] == model]
        result = {"model": model, "draws": draws}
        for key in METRICS:
            values = [r[key] for r in per_draw]
            result[f"{key}_mean"] = np.mean(values)
            result[f"{key}_sd"] = np.std(values, ddof=1) if draws > 1 else None
        across.append(result)
    for name_a, name_b in (("equilibrium", "smoothness"), ("equilibrium", "data_bc"),
                            ("equilibrium", "tps_45_bc"), ("smoothness", "data_bc")):
        for key in ("rmse_all", "rmse_interior", "rmse_boundary", "fd_residual_mse"):
            a = [r[key] for r in by_draw if r["model"] == name_a]
            b = [r[key] for r in by_draw if r["model"] == name_b]
            delta = np.array(a) - np.array(b)
            mean = float(delta.mean())
            half_width = (float(t.ppf(.975, draws - 1) * delta.std(ddof=1) / np.sqrt(draws))
                          if draws > 1 else None)
            paired.append({"comparison": f"{name_a} minus {name_b}", "metric": key,
                           "independent_draws": draws, "mean_paired_delta": mean,
                           "paired_ci95_lower": mean - half_width if draws > 1 else None,
                           "paired_ci95_upper": mean + half_width if draws > 1 else None,
                           "draws_where_first_lower": int((delta < 0).sum())})
    return by_draw, across, paired


def plot_example(path, mesh, arrays, samples, seed, compact=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    model_names = MODELS[3:] if compact else MODELS
    titles = ("Truth", *(LABELS[MODELS.index(model)] for model in model_names))
    exemplar = [mesh.truth] + [
        arrays[f"draw00_{model}_{seed if model in MODELS[3:] else 'fixed'}"] for model in model_names
    ]
    magnitudes = [np.linalg.norm(a, axis=1) for a in exemplar]
    errors = [np.linalg.norm(a - mesh.truth, axis=1) for a in exemplar]
    figsize = (8.1, 3.8) if compact else (18, 5.9)
    fig, axes = plt.subplots(2, len(exemplar), figsize=figsize, layout="constrained")
    half = mesh.spacing / 2
    extent = [-1 - half, 1 + half, -1 - half, 1 + half]
    for row, values, cmap, label in ((0, magnitudes, "viridis", "Displacement magnitude"),
                                    (1, errors, "magma", "Vector error magnitude")):
        vmax = max(float(np.max(a)) for a in values)
        for col, (name, values_at_pixels) in enumerate(zip(titles, values, strict=True)):
            ax = axes[row, col]
            panel = np.full(mesh.mask.shape, np.nan)
            panel[mesh.mask] = values_at_pixels
            image = ax.imshow(panel, extent=extent, vmin=0, vmax=vmax, cmap=cmap, origin="lower")
            for radius in (R_IN, R_OUT):
                ax.add_patch(Circle((0, 0), radius, fill=False, color="0.6", ls=":", lw=.65))
            if row == 0:
                ax.set_title(name)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(label)
            if row == col == 0:
                ids = [int(r["mask_index"]) for r in samples if r["draw"] == 0 and r["split"] == "fit"]
                ax.scatter(*mesh.point[ids].T, s=4, c="white", alpha=.85, linewidths=0)
        fig.colorbar(image, ax=list(axes[row]), shrink=.84)
    fig.savefig(path, dpi=300 if compact else 240)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=len(DRAW_SEEDS))
    parser.add_argument("--inits", type=int, default=len(FIT_SEEDS))
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (1 <= args.draws <= len(DRAW_SEEDS) and 1 <= args.inits <= len(FIT_SEEDS)
            and args.jobs > 0 and args.epochs > 0):
        parser.error("draws/inits must fit the recorded seed lists and jobs/epochs must be positive")
    out = args.output.resolve()
    project_outputs = Path(__file__).resolve().parents[1]
    if project_outputs not in out.parents and out != project_outputs:
        parser.error("output must be within work/results")
    out.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    mesh = domain()
    truth_metrics = estimate_metrics(mesh.truth, mesh.boundary_truth, mesh)
    settings = {
        "experiment": "Independent reconstruction of the documented synthetic annulus protocol",
        "grid": [GRID, GRID], "axis_limits": [-1, 1], "spacing": mesh.spacing,
        "valid_count": int(mesh.mask.sum()), "interior_count": int(mesh.interior.sum()),
        "boundary_count": int((~mesh.interior).sum()), "inner_radius": R_IN, "outer_radius": R_OUT,
        "inner_radial_displacement": U_IN, "outer_radial_displacement": U_OUT,
        "radial_ground_truth": "u_r = A*r + B/r; A=(U_OUT*R_OUT-U_IN*R_IN)/(R_OUT^2-R_IN^2); B=U_IN*R_IN-A*R_IN^2",
        "lame_lambda_truth": LAME_LAMBDA, "lame_mu_truth": LAME_MU,
        "lame_lambda_fd": LAME_LAMBDA, "lame_mu_fd": LAME_MU, "body_force": [0, 0],
        "plane_strain": True, "boundary_sites_per_circle": BOUNDARY_POINTS_PER_CIRCLE,
        "fit_observations": N_FIT, "validation_observations": N_VALIDATION,
        "component_noise_sd_over_field_rms": NOISE_FRACTION,
        "truth_field_rms": vector_rmse(mesh.truth),
        "component_noise_sd": NOISE_FRACTION * vector_rmse(mesh.truth),
        "first_draw_seed": DRAW_SEEDS[0], "draw_seeds": DRAW_SEEDS[:args.draws],
        "initialization_seeds": FIT_SEEDS[:args.inits], "tuning_initialization_seed": TUNING_SEED,
        "architecture": [2, WIDTH, WIDTH, 2], "activation": "tanh",
        "initialization": "PyTorch Linear defaults; same CPU seed per model within each pair",
        "dtype": "float32 training; float64 evaluation and analytical field",
        "optimizer": "Adam defaults other than learning rate; full batch",
        "learning_rate": LR, "minimum_learning_rate": LR_MIN,
        "learning_rate_schedule": "cosine", "epochs": args.epochs, "device": "CPU",
        "data_weight": 1.0, "boundary_weight": 1.0, "regularization_grid": WEIGHTS,
        "weight_selection": "lowest vector RMSE on 15 noisy held-out observations at fixed tuning seed, separately for each draw and regularizer; ties choose smallest weight",
        "units": "dimensionless length, displacement and elastic constants for this synthetic problem",
        "network_output_scale": U_IN, "TPS_smoothing": 0.0, "TPS_polynomial_degree": 1,
        "truth_fd_residual_mse": truth_metrics["fd_residual_mse"],
        "common_fd_stencil": "centered second derivatives with diagonal mixed derivative; complete 3x3 stencils",
        "evaluation": "vector RMSE, RMS-relative error and mean squared vector equilibrium residual",
        "aggregation": "initialization means per observation/noise draw, then mean and sample SD across independent draws",
        "paired_comparisons": "two-sided 95% t interval for draw-level paired mean differences",
        "figure_draw": 0, "figure_initialization_seed": FIT_SEEDS[0],
        "jobs": args.jobs, "torch_threads_per_worker": 1,
        "versions": {"python": platform.python_version(), "platform": platform.platform(),
                     "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__},
    }
    print(json.dumps({k: settings[k] for k in ("valid_count", "interior_count", "boundary_count",
                                              "component_noise_sd", "truth_fd_residual_mse")}),
          flush=True)
    tasks = [(draw, seed, FIT_SEEDS[:args.inits], args.epochs)
             for draw, seed in enumerate(DRAW_SEEDS[:args.draws])]
    all_rows, all_trials, all_samples = [], [], []
    predictions = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for draw, (rows, trials, samples, arrays) in enumerate(pool.map(evaluate_draw, tasks)):
            all_rows.extend(rows)
            all_trials.extend(trials)
            all_samples.extend(samples)
            predictions.update(arrays)
            print(f"Draw {draw + 1}/{args.draws} completed; elapsed {time.perf_counter() - start:.1f}s",
                  flush=True)
    by_draw, across, paired = summarize(all_rows, args.draws)
    write_csv(out / "fit_metrics.csv", all_rows)
    write_csv(out / "weight_selection.csv", all_trials)
    write_csv(out / "noisy_observations.csv", all_samples)
    write_csv(out / "draw_metrics.csv", by_draw)
    write_csv(out / "summary.csv", across)
    write_csv(out / "paired_comparisons.csv", paired)
    np.savez_compressed(out / "fields.npz", xy=mesh.point, mask=mesh.mask,
                        interior=mesh.interior, truth=mesh.truth, **predictions)
    plot_example(out / "annulus_example.png", mesh, predictions, all_samples, FIT_SEEDS[0])
    plot_example(out / "annulus_manuscript.png", mesh, predictions, all_samples, FIT_SEEDS[0],
                 compact=True)
    settings["wall_seconds"] = time.perf_counter() - start
    (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"Completed in {settings['wall_seconds']:.1f}s. Results: {out}", flush=True)


if __name__ == "__main__":
    main()
