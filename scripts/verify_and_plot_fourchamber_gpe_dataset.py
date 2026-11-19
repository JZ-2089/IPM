#!/usr/bin/env python3
"""
Verify the Four-Chamber Electromechanics Gaussian Process Emulator Training Dataset
and generate presentation-ready plots.

Dataset:
    Strocchi et al. (2022), Zenodo DOI: 10.5281/zenodo.7405335

What this script does:
    1. Optional download of the six Zenodo tar.xz files.
    2. Optional safe extraction of the archives.
    3. Recursive discovery of parameters.csv / outputs.csv pairs.
    4. Dataset integrity checks: row alignment, missing values, duplicate columns,
       numeric consistency, constant columns, and finite-value checks.
    5. Optional lightweight held-out emulator smoke test.
    6. Optional presentation plots:
       - module sample counts
       - input/output variable counts
       - data-quality flags
       - parameter-output dimension scatter
       - parameter correlation heatmap
       - output correlation heatmap
       - parameter PCA/latent-space plot
       - emulator predicted-vs-actual plot
       - emulator residual plot
       - emulator uncertainty-interval plot
       - metric summary figure

Example usage:
    # Full workflow: download, extract, verify, smoke-test, and generate figures
    python verify_and_plot_fourchamber_gpe_dataset.py \
        --download \
        --extract \
        --data-dir ./strocchi_gpe_data \
        --make-plots \
        --plots-dir ./presentation_figures \
        --json-out verification_report.json

    # If you already downloaded/extracted the dataset
    python verify_and_plot_fourchamber_gpe_dataset.py \
        --data-dir ./strocchi_gpe_data \
        --make-plots \
        --plots-dir ./presentation_figures

Notes:
    - The emulator smoke test is intentionally lightweight. It is not a full
      reproduction of the original global sensitivity analysis.
    - The plotting functions use matplotlib only and save PNG files suitable for
      slides. No specific colours or styles are hard-coded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tarfile
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

ZENODO_RECORD = "7405335"
BASE_URL = f"https://zenodo.org/records/{ZENODO_RECORD}/files"

# File names and MD5 values listed on the Zenodo record.
ZENODO_FILES: Dict[str, str] = {
    "atrial_cell_model.tar.xz": "f0eb356585799aff5c79acefb9be280e",
    "CircAdapt.tar.xz": "e3d2ee66ef8932693046fd32327662e3",
    "fourchamber.tar.xz": "665a1dc951ca21c3f0415f3e7893f955",
    "passive_mechanics.tar.xz": "b00377065da70e21caeebd9c2fcc7d94",
    "tissue_electrophysiology.tar.xz": "ef4c21aef04568b43efad088d3f38b1c",
    "ventricular_cell_model.tar.xz": "3fb2b6ee5112ce9f846e259b62ea7073",
}


@dataclass
class PairReport:
    module: str
    parameters_path: str
    outputs_path: str
    n_samples_parameters: int
    n_samples_outputs: int
    n_parameter_columns: int
    n_output_columns: int
    aligned_rows: bool
    duplicate_parameter_columns: List[str]
    duplicate_output_columns: List[str]
    missing_parameter_values: int
    missing_output_values: int
    non_numeric_parameter_columns: List[str]
    non_numeric_output_columns: List[str]
    constant_parameter_columns: List[str]
    constant_output_columns: List[str]
    infinite_parameter_values: int
    infinite_output_values: int
    status: str


@dataclass
class SmokeTestReport:
    module: str
    target_output: str
    model: str
    n_train: int
    n_test: int
    n_features: int
    rmse: float
    mae: float
    r2: float
    coverage_95: Optional[float]
    runtime_seconds: float
    note: str


@dataclass
class PlotReport:
    path: str
    description: str


# -----------------------------------------------------------------------------
# Download and extraction utilities
# -----------------------------------------------------------------------------


def md5sum(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_file(filename: str, out_dir: Path, overwrite: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / filename
    expected_md5 = ZENODO_FILES[filename]
    if dest.exists() and not overwrite:
        actual = md5sum(dest)
        if actual == expected_md5:
            print(f"[download] {filename} already exists and MD5 matches.")
            return dest
        print(f"[download] {filename} exists but MD5 mismatch; re-downloading.")

    url = f"{BASE_URL}/{filename}?download=1"
    print(f"[download] Fetching {url}")
    urllib.request.urlretrieve(url, dest)
    actual = md5sum(dest)
    if actual != expected_md5:
        raise RuntimeError(f"MD5 mismatch for {filename}: expected {expected_md5}, got {actual}")
    return dest


def is_within_directory(directory: Path, target: Path) -> bool:
    directory = directory.resolve()
    target = target.resolve()
    try:
        target.relative_to(directory)
        return True
    except ValueError:
        return False


def safe_extract_tar(archive_path: Path, extract_dir: Path) -> None:
    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract] {archive_path.name} -> {extract_dir}")
    with tarfile.open(archive_path, mode="r:xz") as tar:
        for member in tar.getmembers():
            target_path = extract_dir / member.name
            if not is_within_directory(extract_dir, target_path):
                raise RuntimeError(f"Unsafe path in archive {archive_path}: {member.name}")
        tar.extractall(path=extract_dir)


# -----------------------------------------------------------------------------
# Dataset discovery and verification
# -----------------------------------------------------------------------------


def discover_pairs(root: Path) -> List[Tuple[Path, Path]]:
    pairs: List[Tuple[Path, Path]] = []
    for param_path in sorted(root.rglob("parameters.csv")):
        output_path = param_path.parent / "outputs.csv"
        if output_path.exists():
            pairs.append((param_path, output_path))
    return pairs


def duplicate_columns(columns: Iterable[str]) -> List[str]:
    seen = set()
    dup = []
    for col in columns:
        if col in seen and col not in dup:
            dup.append(str(col))
        seen.add(col)
    return dup


def numeric_profile(df: pd.DataFrame) -> Tuple[List[str], int, List[str]]:
    """Return non-numeric columns, infinite values, and constant numeric columns."""
    non_numeric: List[str] = []
    inf_count = 0
    constant_cols: List[str] = []
    for col in df.columns:
        series = pd.to_numeric(df[col], errors="coerce")
        original_non_null = int(df[col].notna().sum())
        numeric_non_null = int(series.notna().sum())
        if original_non_null > 0 and numeric_non_null < original_non_null:
            non_numeric.append(str(col))
            continue
        arr = series.to_numpy(dtype=float)
        finite_mask = np.isfinite(arr)
        inf_count += int(np.isinf(arr).sum())
        finite_values = arr[finite_mask]
        if finite_values.size > 0 and np.nanstd(finite_values) == 0:
            constant_cols.append(str(col))
    return non_numeric, inf_count, constant_cols


def validate_pair(param_path: Path, output_path: Path, root: Path) -> PairReport:
    module = str(param_path.parent.relative_to(root))
    status = "ok"
    try:
        params = pd.read_csv(param_path)
        outputs = pd.read_csv(output_path)
    except Exception as exc:  # noqa: BLE001
        return PairReport(
            module=module,
            parameters_path=str(param_path),
            outputs_path=str(output_path),
            n_samples_parameters=0,
            n_samples_outputs=0,
            n_parameter_columns=0,
            n_output_columns=0,
            aligned_rows=False,
            duplicate_parameter_columns=[],
            duplicate_output_columns=[],
            missing_parameter_values=0,
            missing_output_values=0,
            non_numeric_parameter_columns=[],
            non_numeric_output_columns=[],
            constant_parameter_columns=[],
            constant_output_columns=[],
            infinite_parameter_values=0,
            infinite_output_values=0,
            status=f"read_error: {exc}",
        )

    non_num_params, inf_params, const_params = numeric_profile(params)
    non_num_outputs, inf_outputs, const_outputs = numeric_profile(outputs)
    aligned = len(params) == len(outputs)
    if not aligned:
        status = "row_mismatch"
    if len(params) == 0 or len(outputs) == 0:
        status = "empty_file"

    return PairReport(
        module=module,
        parameters_path=str(param_path),
        outputs_path=str(output_path),
        n_samples_parameters=int(len(params)),
        n_samples_outputs=int(len(outputs)),
        n_parameter_columns=int(params.shape[1]),
        n_output_columns=int(outputs.shape[1]),
        aligned_rows=bool(aligned),
        duplicate_parameter_columns=duplicate_columns(params.columns),
        duplicate_output_columns=duplicate_columns(outputs.columns),
        missing_parameter_values=int(params.isna().sum().sum()),
        missing_output_values=int(outputs.isna().sum().sum()),
        non_numeric_parameter_columns=non_num_params,
        non_numeric_output_columns=non_num_outputs,
        constant_parameter_columns=const_params,
        constant_output_columns=const_outputs,
        infinite_parameter_values=inf_params,
        infinite_output_values=inf_outputs,
        status=status,
    )


def choose_smoke_test_pair(pairs: List[Tuple[Path, Path]], root: Path, target_module: str) -> Tuple[Path, Path]:
    target_module_lower = target_module.lower()
    for p, o in pairs:
        if target_module_lower in str(p.parent.relative_to(root)).lower():
            return p, o
    for p, o in pairs:
        if "fourchamber" in str(p.parent.relative_to(root)).lower():
            return p, o
    return pairs[0]


def numeric_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Keep columns that are fully numeric after coercion and contain no NaN/Inf."""
    numeric_cols = []
    for col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce")
        if s.notna().sum() == df[col].notna().sum() and s.notna().sum() > 0:
            numeric_cols.append(col)
    out = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan)
    return out.dropna(axis=1, how="any")


def drop_constant_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df.loc[:, df.nunique(dropna=True) > 1]


def select_top_variance_columns(df: pd.DataFrame, max_cols: int) -> pd.DataFrame:
    if df.empty or df.shape[1] <= max_cols:
        return df
    variances = df.var(axis=0, numeric_only=True).sort_values(ascending=False)
    return df[variances.index[:max_cols]]


def choose_target_output(Ydf: pd.DataFrame, requested: Optional[str] = None) -> str:
    if Ydf.empty:
        raise RuntimeError("No numeric output columns available.")
    columns = list(Ydf.columns)
    if requested:
        for col in columns:
            if col == requested:
                return str(col)
        req_lower = requested.lower()
        for col in columns:
            if req_lower in str(col).lower():
                return str(col)
        raise RuntimeError(f"Requested target output '{requested}' was not found in output columns.")

    # Try to select a clinically interpretable pressure/volume biomarker if present.
    preferences = [
        "lvedv", "lv_edv", "left_ventricular_end_diastolic_volume", "edv",
        "lvesv", "lv_esv", "volume", "pressure", "pmax", "dpdt",
    ]
    lowered = {str(c).lower().replace(" ", "_").replace("-", "_"): c for c in columns}
    for pref in preferences:
        for key, original in lowered.items():
            if pref in key:
                return str(original)
    return str(columns[0])


# -----------------------------------------------------------------------------
# Lightweight emulator smoke test
# -----------------------------------------------------------------------------


def run_smoke_test(
    pair: Tuple[Path, Path],
    root: Path,
    max_rows: int = 250,
    max_features: int = 30,
    random_state: int = 7,
    target_output: Optional[str] = None,
) -> Tuple[SmokeTestReport, Dict[str, List[float]]]:
    start = time.time()
    param_path, output_path = pair
    module = str(param_path.parent.relative_to(root))
    params = pd.read_csv(param_path)
    outputs = pd.read_csv(output_path)
    Xdf = drop_constant_columns(numeric_matrix(params))
    Ydf = drop_constant_columns(numeric_matrix(outputs))
    if Xdf.empty or Ydf.empty:
        raise RuntimeError(f"Smoke test cannot run for {module}: no usable numeric features/outputs.")

    # Use the same number of rows from both tables. They should be aligned, but
    # this keeps the smoke test safe if a dataset has already been partially edited.
    n = min(len(Xdf), len(Ydf))
    Xdf = Xdf.iloc[:n].reset_index(drop=True)
    Ydf = Ydf.iloc[:n].reset_index(drop=True)

    if n > max_rows:
        rng = np.random.default_rng(random_state)
        idx = np.sort(rng.choice(np.arange(n), size=max_rows, replace=False))
        Xdf = Xdf.iloc[idx].reset_index(drop=True)
        Ydf = Ydf.iloc[idx].reset_index(drop=True)
        n = max_rows

    Xdf = select_top_variance_columns(Xdf, max_features)
    target = choose_target_output(Ydf, requested=target_output)

    X = Xdf.to_numpy(dtype=float)
    y = Ydf[target].to_numpy(dtype=float)

    rng = np.random.default_rng(random_state)
    perm = rng.permutation(n)
    split = max(1, int(0.8 * n))
    train_idx = perm[:split]
    test_idx = perm[split:]
    if len(test_idx) == 0:
        raise RuntimeError("Not enough rows for a held-out smoke test.")

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    note = ""
    model_name = "GaussianProcessRegressor"
    y_std: Optional[np.ndarray] = None
    try:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * RBF(length_scale=np.ones(X_train_scaled.shape[1]), length_scale_bounds=(1e-2, 1e2))
            + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-10, 1e1))
        )
        model = GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-8,
            normalize_y=True,
            random_state=random_state,
            n_restarts_optimizer=0,
        )
        model.fit(X_train_scaled, y_train)
        y_pred, y_std = model.predict(X_test_scaled, return_std=True)
    except Exception as exc:  # noqa: BLE001
        # Fallback: ridge regression via numpy. This keeps the script useful even
        # on minimal Python installations where scikit-learn is unavailable.
        model_name = "ridge_least_squares_fallback"
        note = f"scikit-learn GPR unavailable or failed; used ridge fallback. Reason: {exc}"
        X_mean = X_train.mean(axis=0)
        X_std_scale = X_train.std(axis=0)
        X_std_scale[X_std_scale == 0] = 1.0
        Xtr = (X_train - X_mean) / X_std_scale
        Xte = (X_test - X_mean) / X_std_scale
        Xtr_aug = np.c_[np.ones(len(Xtr)), Xtr]
        Xte_aug = np.c_[np.ones(len(Xte)), Xte]
        lam = 1e-6
        beta = np.linalg.solve(Xtr_aug.T @ Xtr_aug + lam * np.eye(Xtr_aug.shape[1]), Xtr_aug.T @ y_train)
        y_pred = Xte_aug @ beta

    err = y_pred - y_test
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    denom = float(np.sum((y_test - np.mean(y_test)) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / denom) if denom > 0 else float("nan")
    coverage_95: Optional[float] = None
    if y_std is not None:
        lower = y_pred - 1.96 * y_std
        upper = y_pred + 1.96 * y_std
        coverage_95 = float(np.mean((y_test >= lower) & (y_test <= upper)))

    runtime = float(time.time() - start)
    report = SmokeTestReport(
        module=module,
        target_output=target,
        model=model_name,
        n_train=int(len(train_idx)),
        n_test=int(len(test_idx)),
        n_features=int(X_train.shape[1]),
        rmse=rmse,
        mae=mae,
        r2=r2,
        coverage_95=coverage_95,
        runtime_seconds=runtime,
        note=note,
    )
    artifacts = {
        "y_test": [float(v) for v in y_test],
        "y_pred": [float(v) for v in y_pred],
        "residual": [float(v) for v in err],
        "y_std": [float(v) for v in y_std] if y_std is not None else [],
    }
    return report, artifacts


# -----------------------------------------------------------------------------
# Plotting utilities
# -----------------------------------------------------------------------------


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def sanitize_filename(text: str, max_len: int = 80) -> str:
    text = str(text).strip().replace("/", "_").replace("\\", "_")
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:max_len] or "plot"


def top_level_module(module: str) -> str:
    module = str(module).replace("\\", "/")
    return module.split("/")[0] if module else "root"


def savefig(fig, path: Path) -> PlotReport:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=250, bbox_inches="tight")
    _plt().close(fig)
    return PlotReport(path=str(path), description=path.stem.replace("_", " "))


def plot_dataset_overview(pair_reports: List[PairReport], plots_dir: Path) -> List[PlotReport]:
    plt = _plt()
    plots: List[PlotReport] = []
    if not pair_reports:
        return plots

    df = pd.DataFrame([asdict(r) for r in pair_reports])
    df["top_module"] = df["module"].apply(top_level_module)
    grouped = (
        df.groupby("top_module", as_index=False)
        .agg(
            n_pairs=("module", "count"),
            n_samples=("n_samples_parameters", "sum"),
            mean_parameter_columns=("n_parameter_columns", "mean"),
            mean_output_columns=("n_output_columns", "mean"),
            missing_values=("missing_parameter_values", "sum"),
        )
        .sort_values("n_samples", ascending=True)
    )

    # Figure 1: samples by top-level module.
    fig, ax = plt.subplots(figsize=(10, max(4, 0.55 * len(grouped))))
    ax.barh(grouped["top_module"], grouped["n_samples"])
    ax.set_xlabel("Total paired simulation samples")
    ax.set_ylabel("Dataset module")
    ax.set_title("Four-Chamber GPE Dataset: Simulation Samples by Module")
    for i, v in enumerate(grouped["n_samples"]):
        ax.text(v, i, f" {int(v):,}", va="center", fontsize=8)
    plots.append(savefig(fig, plots_dir / "01_dataset_module_sample_counts.png"))

    # Figure 2: average input/output columns by top-level module.
    grouped2 = grouped.sort_values("top_module")
    x = np.arange(len(grouped2))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - width / 2, grouped2["mean_parameter_columns"], width, label="Input parameters")
    ax.bar(x + width / 2, grouped2["mean_output_columns"], width, label="Output biomarkers")
    ax.set_xticks(x)
    ax.set_xticklabels(grouped2["top_module"], rotation=30, ha="right")
    ax.set_ylabel("Mean number of columns per paired file")
    ax.set_title("Input and Output Dimensionality by Dataset Module")
    ax.legend()
    plots.append(savefig(fig, plots_dir / "02_dataset_input_output_columns.png"))

    # Figure 3: data-quality flags.
    quality = {
        "row mismatch pairs": int((~df["aligned_rows"]).sum()),
        "pairs with missing values": int(((df["missing_parameter_values"] + df["missing_output_values"]) > 0).sum()),
        "pairs with non-numeric columns": int(
            (df["non_numeric_parameter_columns"].apply(len) + df["non_numeric_output_columns"].apply(len) > 0).sum()
        ),
        "pairs with infinite values": int(((df["infinite_parameter_values"] + df["infinite_output_values"]) > 0).sum()),
        "pairs with constant columns": int(
            (df["constant_parameter_columns"].apply(len) + df["constant_output_columns"].apply(len) > 0).sum()
        ),
    }
    qlabels = list(quality.keys())
    qvalues = list(quality.values())
    qx = np.arange(len(qlabels))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(qx, qvalues)
    ax.set_ylabel("Number of paired datasets")
    ax.set_title("Dataset Verification Flags")
    ax.set_xticks(qx)
    ax.set_xticklabels(qlabels, rotation=25, ha="right")
    for i, v in enumerate(qvalues):
        ax.text(i, v, f" {v}", ha="center", va="bottom", fontsize=8)
    plots.append(savefig(fig, plots_dir / "03_dataset_quality_flags.png"))

    # Figure 4: parameter-output dimensions for each pair.
    fig, ax = plt.subplots(figsize=(8, 6))
    sizes = np.sqrt(np.maximum(df["n_samples_parameters"].to_numpy(dtype=float), 1.0))
    sizes = 20 + 4 * sizes / max(float(sizes.max()), 1.0) * 80
    ax.scatter(df["n_parameter_columns"], df["n_output_columns"], s=sizes, alpha=0.75)
    ax.set_xlabel("Number of input parameter columns")
    ax.set_ylabel("Number of output columns")
    ax.set_title("Input-Output Dimensionality Across Paired Datasets")
    ax.grid(True, linewidth=0.5, alpha=0.4)
    plots.append(savefig(fig, plots_dir / "04_parameter_output_dimension_scatter.png"))

    return plots


def _short_ticklabels(labels: List[str], max_len: int = 22) -> List[str]:
    out = []
    for label in labels:
        label = str(label)
        out.append(label if len(label) <= max_len else label[: max_len - 1] + "…")
    return out


def plot_pair_diagnostics(
    pair: Tuple[Path, Path],
    root: Path,
    plots_dir: Path,
    max_corr_cols: int = 18,
    max_pca_rows: int = 1200,
    target_output: Optional[str] = None,
) -> List[PlotReport]:
    plt = _plt()
    plots: List[PlotReport] = []
    param_path, output_path = pair
    module = str(param_path.parent.relative_to(root))
    safe_module = sanitize_filename(module)
    params = pd.read_csv(param_path)
    outputs = pd.read_csv(output_path)
    Xdf = drop_constant_columns(numeric_matrix(params))
    Ydf = drop_constant_columns(numeric_matrix(outputs))

    # Figure 5: input-parameter correlation heatmap.
    Xcorr_df = select_top_variance_columns(Xdf, max_corr_cols)
    if Xcorr_df.shape[1] >= 2:
        corr = Xcorr_df.corr().to_numpy()
        fig, ax = plt.subplots(figsize=(9, 7))
        im = ax.imshow(corr, aspect="auto")
        ax.set_title(f"Input Parameter Correlation Heatmap\n{module}")
        labels = _short_ticklabels(list(Xcorr_df.columns))
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plots.append(savefig(fig, plots_dir / f"05_input_parameter_correlation_{safe_module}.png"))

    # Figure 6: output-biomarker correlation heatmap.
    Ycorr_df = select_top_variance_columns(Ydf, max_corr_cols)
    if Ycorr_df.shape[1] >= 2:
        corr = Ycorr_df.corr().to_numpy()
        fig, ax = plt.subplots(figsize=(9, 7))
        im = ax.imshow(corr, aspect="auto")
        ax.set_title(f"Output Biomarker Correlation Heatmap\n{module}")
        labels = _short_ticklabels(list(Ycorr_df.columns))
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plots.append(savefig(fig, plots_dir / f"06_output_biomarker_correlation_{safe_module}.png"))

    # Figure 7: PCA scatter of the input parameter design.
    if Xdf.shape[0] >= 3 and Xdf.shape[1] >= 2:
        n = min(len(Xdf), len(Ydf), max_pca_rows)
        rng = np.random.default_rng(7)
        idx = np.arange(min(len(Xdf), len(Ydf)))
        if len(idx) > n:
            idx = np.sort(rng.choice(idx, size=n, replace=False))
        X = Xdf.iloc[idx].to_numpy(dtype=float)
        X_mean = X.mean(axis=0)
        X_std = X.std(axis=0)
        X_std[X_std == 0] = 1.0
        Xz = (X - X_mean) / X_std
        # SVD-based PCA without requiring scikit-learn.
        _, _, vt = np.linalg.svd(Xz, full_matrices=False)
        scores = Xz @ vt[:2].T
        fig, ax = plt.subplots(figsize=(8, 6))
        scatter_kwargs = {"s": 20, "alpha": 0.8}
        try:
            target = choose_target_output(Ydf, requested=target_output)
            yvals = Ydf.iloc[idx][target].to_numpy(dtype=float)
            sc = ax.scatter(scores[:, 0], scores[:, 1], c=yvals, **scatter_kwargs)
            fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label=f"Output: {target}")
        except Exception:  # noqa: BLE001
            ax.scatter(scores[:, 0], scores[:, 1], **scatter_kwargs)
        ax.set_xlabel("Parameter design PC1")
        ax.set_ylabel("Parameter design PC2")
        ax.set_title(f"Low-Dimensional View of Parameter Design\n{module}")
        ax.grid(True, linewidth=0.5, alpha=0.4)
        plots.append(savefig(fig, plots_dir / f"07_parameter_design_pca_{safe_module}.png"))

    return plots


def plot_smoke_test_results(
    smoke: SmokeTestReport,
    artifacts: Dict[str, List[float]],
    plots_dir: Path,
) -> List[PlotReport]:
    plt = _plt()
    plots: List[PlotReport] = []
    safe_module = sanitize_filename(smoke.module)
    y_test = np.asarray(artifacts.get("y_test", []), dtype=float)
    y_pred = np.asarray(artifacts.get("y_pred", []), dtype=float)
    residual = np.asarray(artifacts.get("residual", []), dtype=float)
    y_std_values = artifacts.get("y_std", [])
    y_std = np.asarray(y_std_values, dtype=float) if y_std_values else None
    if y_test.size == 0 or y_pred.size == 0:
        return plots

    # Figure 8: predicted vs actual.
    fig, ax = plt.subplots(figsize=(7.5, 7))
    ax.scatter(y_test, y_pred, alpha=0.8)
    lo = float(np.nanmin([np.nanmin(y_test), np.nanmin(y_pred)]))
    hi = float(np.nanmax([np.nanmax(y_test), np.nanmax(y_pred)]))
    if np.isfinite(lo) and np.isfinite(hi) and lo != hi:
        ax.plot([lo, hi], [lo, hi], linewidth=1.5)
    ax.set_xlabel("Held-out simulator output")
    ax.set_ylabel("Emulator prediction")
    ax.set_title(f"Held-Out Emulator Accuracy\n{smoke.target_output}")
    ax.grid(True, linewidth=0.5, alpha=0.4)
    plots.append(savefig(fig, plots_dir / f"08_emulator_predicted_vs_actual_{safe_module}.png"))

    # Figure 9: residuals.
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(y_pred, residual, alpha=0.8)
    ax.axhline(0.0, linewidth=1.2)
    ax.set_xlabel("Emulator prediction")
    ax.set_ylabel("Prediction error: prediction - simulator")
    ax.set_title(f"Held-Out Emulator Residuals\n{smoke.target_output}")
    ax.grid(True, linewidth=0.5, alpha=0.4)
    plots.append(savefig(fig, plots_dir / f"09_emulator_residuals_{safe_module}.png"))

    # Figure 10: uncertainty intervals, if GPR predictive std is available.
    if y_std is not None and y_std.size == y_test.size:
        order = np.argsort(y_test)
        x = np.arange(len(order))
        lower = y_pred[order] - 1.96 * y_std[order]
        upper = y_pred[order] + 1.96 * y_std[order]
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.fill_between(x, lower, upper, alpha=0.25, label="Approx. 95% predictive interval")
        ax.plot(x, y_pred[order], label="Emulator mean")
        ax.scatter(x, y_test[order], s=18, label="Held-out simulator output")
        ax.set_xlabel("Held-out cases sorted by simulator output")
        ax.set_ylabel(smoke.target_output)
        ax.set_title("Predictive Uncertainty on Held-Out Cases")
        ax.legend()
        ax.grid(True, linewidth=0.5, alpha=0.4)
        plots.append(savefig(fig, plots_dir / f"10_emulator_uncertainty_intervals_{safe_module}.png"))

    # Figure 11: metric summary as a slide-friendly panel.
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.axis("off")
    coverage = "not available" if smoke.coverage_95 is None else f"{100 * smoke.coverage_95:.1f}%"
    text = (
        "Lightweight emulator smoke test\n\n"
        f"Module: {smoke.module}\n"
        f"Target output: {smoke.target_output}\n"
        f"Model: {smoke.model}\n"
        f"Train / test rows: {smoke.n_train} / {smoke.n_test}\n"
        f"Input features used: {smoke.n_features}\n\n"
        f"RMSE: {smoke.rmse:.4g}\n"
        f"MAE: {smoke.mae:.4g}\n"
        f"R²: {smoke.r2:.4g}\n"
        f"Approx. 95% coverage: {coverage}\n"
        f"Runtime: {smoke.runtime_seconds:.3f} seconds"
    )
    ax.text(0.03, 0.95, text, va="top", ha="left", fontsize=13)
    if smoke.note:
        ax.text(0.03, 0.08, f"Note: {smoke.note}", va="bottom", ha="left", fontsize=8, wrap=True)
    plots.append(savefig(fig, plots_dir / f"11_emulator_metric_summary_{safe_module}.png"))

    return plots


def make_all_plots(
    reports: List[PairReport],
    pairs: List[Tuple[Path, Path]],
    root: Path,
    plots_dir: Path,
    target_module: str,
    target_output: Optional[str],
    smoke_report: Optional[SmokeTestReport],
    smoke_artifacts: Optional[Dict[str, List[float]]],
    max_corr_cols: int,
    max_pca_rows: int,
) -> List[PlotReport]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    all_plots: List[PlotReport] = []
    all_plots.extend(plot_dataset_overview(reports, plots_dir))

    pair = choose_smoke_test_pair(pairs, root, target_module)
    all_plots.extend(
        plot_pair_diagnostics(
            pair=pair,
            root=root,
            plots_dir=plots_dir,
            max_corr_cols=max_corr_cols,
            max_pca_rows=max_pca_rows,
            target_output=target_output,
        )
    )

    if smoke_report is not None and smoke_artifacts is not None:
        all_plots.extend(plot_smoke_test_results(smoke_report, smoke_artifacts, plots_dir))

    return all_plots


# -----------------------------------------------------------------------------
# Reporting
# -----------------------------------------------------------------------------


def print_summary(pair_reports: List[PairReport], smoke: Optional[SmokeTestReport], plots: List[PlotReport]) -> None:
    print("\n=== Dataset structure summary ===")
    print(f"Discovered {len(pair_reports)} parameters.csv / outputs.csv pairs.")
    total_param_rows = sum(r.n_samples_parameters for r in pair_reports)
    total_output_rows = sum(r.n_samples_outputs for r in pair_reports)
    print(f"Total parameter rows across pairs: {total_param_rows}")
    print(f"Total output rows across pairs:    {total_output_rows}")
    status_counts: Dict[str, int] = {}
    for r in pair_reports:
        status_counts[r.status] = status_counts.get(r.status, 0) + 1
    print(f"Status counts: {status_counts}")

    print("\n=== Pair-level checks ===")
    for r in pair_reports:
        flags = []
        if not r.aligned_rows:
            flags.append("row_mismatch")
        if r.missing_parameter_values or r.missing_output_values:
            flags.append("missing_values")
        if r.non_numeric_parameter_columns or r.non_numeric_output_columns:
            flags.append("non_numeric")
        if r.infinite_parameter_values or r.infinite_output_values:
            flags.append("infinite")
        flag_text = ", ".join(flags) if flags else "ok"
        print(
            f"- {r.module}: rows {r.n_samples_parameters}/{r.n_samples_outputs}, "
            f"cols {r.n_parameter_columns}/{r.n_output_columns}, flags={flag_text}"
        )

    if smoke is not None:
        print("\n=== Lightweight held-out emulator smoke test ===")
        print(f"Module:        {smoke.module}")
        print(f"Target output: {smoke.target_output}")
        print(f"Model:         {smoke.model}")
        print(f"Train/test:    {smoke.n_train}/{smoke.n_test}")
        print(f"Features:      {smoke.n_features}")
        print(f"RMSE:          {smoke.rmse:.6g}")
        print(f"MAE:           {smoke.mae:.6g}")
        print(f"R2:            {smoke.r2:.6g}")
        print(f"Coverage 95%:  {smoke.coverage_95 if smoke.coverage_95 is not None else 'n/a'}")
        print(f"Runtime:       {smoke.runtime_seconds:.3f} s")
        if smoke.note:
            print(f"Note:          {smoke.note}")

    if plots:
        print("\n=== Presentation plots ===")
        for p in plots:
            print(f"- {p.path}")


# -----------------------------------------------------------------------------
# Command line interface
# -----------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify and plot the Strocchi et al. Four-Chamber GPE Training Dataset."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("./strocchi_gpe_data"), help="Dataset directory or download/extract destination.")
    parser.add_argument("--download", action="store_true", help="Download the six Zenodo tar.xz files into --data-dir/archives.")
    parser.add_argument("--extract", action="store_true", help="Extract tar.xz files from --data-dir/archives into --data-dir/extracted.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite downloaded archives even if they already exist.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a lightweight held-out emulator smoke test on a discovered module.")
    parser.add_argument("--target-module", default="fourchamber", help="Preferred module substring for diagnostics and the smoke test.")
    parser.add_argument("--target-output", default=None, help="Optional output-column name or substring for the smoke-test target.")
    parser.add_argument("--max-smoke-rows", type=int, default=250, help="Maximum rows used by the smoke test to keep it lightweight.")
    parser.add_argument("--max-smoke-features", type=int, default=30, help="Maximum input features used by the smoke-test emulator.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write a JSON verification report.")
    parser.add_argument("--random-state", type=int, default=7, help="Random seed for the smoke-test split.")
    parser.add_argument("--make-plots", action="store_true", help="Generate slide-ready PNG plots.")
    parser.add_argument("--plots-dir", type=Path, default=Path("./presentation_figures"), help="Directory for generated PNG figures.")
    parser.add_argument("--max-corr-cols", type=int, default=18, help="Maximum columns shown in correlation heatmaps.")
    parser.add_argument("--max-pca-rows", type=int, default=1200, help="Maximum rows used for the parameter-space PCA plot.")
    args = parser.parse_args(argv)

    data_dir = args.data_dir.resolve()
    archive_dir = data_dir / "archives"
    extract_dir = data_dir / "extracted"

    if args.download:
        for fname in ZENODO_FILES:
            download_file(fname, archive_dir, overwrite=args.overwrite)

    if args.extract:
        archives = sorted(archive_dir.glob("*.tar.xz"))
        if not archives:
            raise SystemExit(f"No .tar.xz archives found in {archive_dir}. Use --download first or place archives there.")
        for archive in archives:
            safe_extract_tar(archive, extract_dir)
        root = extract_dir
    else:
        # Use extracted folder if present; otherwise use the provided data-dir.
        root = extract_dir if extract_dir.exists() else data_dir

    if not root.exists():
        raise SystemExit(f"Dataset root does not exist: {root}")

    pairs = discover_pairs(root)
    if not pairs:
        raise SystemExit(
            f"No parameters.csv / outputs.csv pairs found under {root}. "
            "Use --download --extract or pass --data-dir pointing to an already extracted dataset."
        )

    reports = [validate_pair(p, o, root) for p, o in pairs]

    smoke_report: Optional[SmokeTestReport] = None
    smoke_artifacts: Optional[Dict[str, List[float]]] = None
    # If plotting is requested, run the smoke test automatically so the script
    # can create accuracy and uncertainty plots.
    if args.smoke_test or args.make_plots:
        pair = choose_smoke_test_pair(pairs, root, args.target_module)
        smoke_report, smoke_artifacts = run_smoke_test(
            pair,
            root,
            max_rows=args.max_smoke_rows,
            max_features=args.max_smoke_features,
            random_state=args.random_state,
            target_output=args.target_output,
        )

    plot_reports: List[PlotReport] = []
    if args.make_plots:
        plot_reports = make_all_plots(
            reports=reports,
            pairs=pairs,
            root=root,
            plots_dir=args.plots_dir.resolve(),
            target_module=args.target_module,
            target_output=args.target_output,
            smoke_report=smoke_report,
            smoke_artifacts=smoke_artifacts,
            max_corr_cols=args.max_corr_cols,
            max_pca_rows=args.max_pca_rows,
        )

    print_summary(reports, smoke_report, plot_reports)

    if args.json_out:
        payload = {
            "zenodo_record": ZENODO_RECORD,
            "dataset_doi": "10.5281/zenodo.7405335",
            "dataset_root": str(root),
            "pair_reports": [asdict(r) for r in reports],
            "smoke_test": asdict(smoke_report) if smoke_report is not None else None,
            "plots": [asdict(p) for p in plot_reports],
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[json] Wrote {args.json_out}")

    bad = [r for r in reports if r.status != "ok" or not r.aligned_rows]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
