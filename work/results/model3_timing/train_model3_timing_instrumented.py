#!/usr/bin/env python3
"""
Starter implementation for Model 3:
a physics-informed multi-output neural surrogate for the
Four-Chamber Electromechanics GPE Training Data.

Important scope
---------------
The Zenodo fourchamber dataset is tabular:
    model parameters -> scalar pressure/volume biomarkers

It does not contain x/y/z coordinates, a cardiac mesh, or node-wise displacement,
strain, or stress fields. Therefore, this script implements a physics-informed
neural *surrogate*, not a spatial PDE PINN.

The model is trained with:
    L_total = L_data + lambda_phys * L_physics

where L_physics can include:
    - positive volume / pressure outputs
    - LV EDV >= LV ESV
    - RV EDV >= RV ESV
    - LV peak pressure >= LV EDP
    - RV peak pressure >= RV EDP
    - optional LV/RV stroke-volume balance

The program can train:
    - a data-only neural baseline
    - the physics-informed surrogate
    - both, using exactly the same train/validation/test split

Input
-----
Either:
    * fourchamber.tar.xz
    * an extracted directory containing parameters.csv and outputs.csv

Examples
--------
Inspect columns and automatic constraint detection:

    python train_physics_informed_fourchamber_surrogate.py \
        --source fourchamber.tar.xz \
        --inspect-only

Quick one-fold comparison:

    python train_physics_informed_fourchamber_surrogate.py \
        --source fourchamber.tar.xz \
        --outdir model3_results \
        --mode both \
        --fold-index 0 \
        --epochs 1200 \
        --warmup-epochs 150 \
        --ramp-epochs 250 \
        --lambda-physics 0.10

Full five-fold comparison:

    python train_physics_informed_fourchamber_surrogate.py \
        --source fourchamber.tar.xz \
        --outdir model3_cv_results \
        --mode both \
        --all-folds \
        --epochs 1200 \
        --lambda-physics 0.10

Optional manual mapping
-----------------------
If automatic output detection fails, supply JSON:

{
  "lv_edv": "exact LV EDV column",
  "lv_esv": "exact LV ESV column",
  "rv_edv": "exact RV EDV column",
  "rv_esv": "exact RV ESV column",
  "lv_edp": "exact LV EDP column",
  "lv_peak_pressure": "exact LV peak-pressure column",
  "rv_edp": "exact RV EDP column",
  "rv_peak_pressure": "exact RV peak-pressure column",
  "positive_outputs": ["column 1", "column 2"]
}

and run with:

    --constraint-map constraint_map.json

Dependencies
------------
    pip install numpy pandas matplotlib scikit-learn torch
"""

from __future__ import annotations

import argparse
import time as _timing_time
import os as _timing_os
import platform as _timing_platform
import sys as _timing_sys
_timing_rows = []
import json
import math
import random
import re
import tarfile
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Reproducibility and data loading
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:xz") as tf:
        base = destination.resolve()
        for member in tf.getmembers():
            target = (destination / member.name).resolve()
            if target != base and base not in target.parents:
                raise RuntimeError(f"Unsafe archive path: {member.name}")
        tf.extractall(destination)


def resolve_dataset(source: Path, temporary_root: Path) -> Tuple[Path, Path]:
    if source.is_file() and source.name.endswith(".tar.xz"):
        extracted = temporary_root / "extracted"
        safe_extract(source, extracted)
        root = extracted
    elif source.is_dir():
        root = source
    else:
        raise FileNotFoundError(
            f"Source must be an extracted directory or .tar.xz archive: {source}"
        )

    candidates: List[Tuple[Path, Path]] = []
    for p_path in root.rglob("parameters.csv"):
        o_path = p_path.parent / "outputs.csv"
        if o_path.exists():
            candidates.append((p_path, o_path))

    if not candidates:
        raise FileNotFoundError(
            f"No parameters.csv / outputs.csv pair was found below {root}"
        )

    for pair in candidates:
        if "fourchamber" in str(pair[0].parent).lower():
            return pair
    return candidates[0]


def strict_numeric_table(df: pd.DataFrame, label: str) -> pd.DataFrame:
    converted = df.apply(pd.to_numeric, errors="coerce")
    non_numeric = [
        str(col)
        for col in df.columns
        if int(converted[col].notna().sum()) < int(df[col].notna().sum())
    ]
    if non_numeric:
        raise ValueError(f"{label} has non-numeric values in: {non_numeric}")

    converted = converted.replace([np.inf, -np.inf], np.nan)
    bad = int(converted.isna().sum().sum())
    if bad:
        raise ValueError(f"{label} contains {bad} missing or infinite values.")

    constant = [
        str(col) for col in converted.columns
        if converted[col].nunique(dropna=False) <= 1
    ]
    if constant:
        print(f"[data] Dropping constant {label} columns: {constant}")
        converted = converted.drop(columns=constant)

    if converted.empty:
        raise ValueError(f"{label} has no usable numeric columns.")
    return converted


def load_tables(parameters_path: Path, outputs_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    params_raw = pd.read_csv(parameters_path)
    outputs_raw = pd.read_csv(outputs_path)

    if len(params_raw) != len(outputs_raw):
        raise ValueError(
            f"Row mismatch: parameters={len(params_raw)}, outputs={len(outputs_raw)}"
        )
    if len(params_raw) < 20:
        raise ValueError("Too few samples for the proposed cross-validation workflow.")

    params = strict_numeric_table(params_raw, "parameters")
    outputs = strict_numeric_table(outputs_raw, "outputs")
    return params, outputs


# ---------------------------------------------------------------------------
# Output-name detection
# ---------------------------------------------------------------------------

def compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


CHAMBER_ALIASES: Mapping[str, Sequence[str]] = {
    "lv": ("lv", "leftventricle", "leftventricular"),
    "rv": ("rv", "rightventricle", "rightventricular"),
}

FEATURE_ALIASES: Mapping[str, Sequence[str]] = {
    "edv": ("edv", "enddiastolicvolume"),
    "esv": ("esv", "endsystolicvolume"),
    "edp": ("edp", "enddiastolicpressure"),
    "peak_pressure": ("peakpressure", "maximumpressure", "maxpressure", "pmax"),
}


def find_output_column(
    columns: Sequence[str],
    chamber: str,
    feature: str,
) -> Optional[str]:
    candidates: List[Tuple[int, str]] = []
    chamber_aliases = CHAMBER_ALIASES[chamber]
    feature_aliases = FEATURE_ALIASES[feature]

    for col in columns:
        name = compact(col)
        chamber_hit = max((len(a) for a in chamber_aliases if a in name), default=0)
        feature_hit = max((len(a) for a in feature_aliases if a in name), default=0)
        if chamber_hit and feature_hit:
            candidates.append((chamber_hit + feature_hit, str(col)))

    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def detect_constraint_columns(output_columns: Sequence[str]) -> Dict[str, object]:
    mapping: Dict[str, object] = {}
    for chamber in ("lv", "rv"):
        mapping[f"{chamber}_edv"] = find_output_column(output_columns, chamber, "edv")
        mapping[f"{chamber}_esv"] = find_output_column(output_columns, chamber, "esv")
        mapping[f"{chamber}_edp"] = find_output_column(output_columns, chamber, "edp")
        mapping[f"{chamber}_peak_pressure"] = find_output_column(
            output_columns, chamber, "peak_pressure"
        )

    positive: List[str] = []
    for col in output_columns:
        name = compact(col)
        derivative = any(token in name for token in ("dpdt", "derivative", "rate"))
        volume_like = any(token in name for token in (
            "volume", "edv", "esv", "vwave"
        ))
        pressure_like = any(token in name for token in (
            "pressure", "edp", "pmax", "peakp"
        ))
        if not derivative and (volume_like or pressure_like):
            positive.append(str(col))
    mapping["positive_outputs"] = sorted(set(positive))
    return mapping


def load_constraint_override(path: Optional[Path]) -> Dict[str, object]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Constraint-map JSON must contain one object.")
    return payload


def merge_constraint_mapping(
    detected: Dict[str, object],
    override: Dict[str, object],
    output_columns: Sequence[str],
) -> Dict[str, object]:
    merged = dict(detected)
    merged.update(override)

    valid = set(map(str, output_columns))
    for key, value in merged.items():
        if key == "positive_outputs":
            if not isinstance(value, list):
                raise ValueError("'positive_outputs' must be a JSON list.")
            unknown = [str(v) for v in value if str(v) not in valid]
            if unknown:
                raise ValueError(f"Unknown positive-output columns: {unknown}")
        elif value is not None and str(value) not in valid:
            raise ValueError(f"Constraint '{key}' maps to unknown column '{value}'.")
    return merged


# ---------------------------------------------------------------------------
# Model and physics loss
# ---------------------------------------------------------------------------

@dataclass
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "Standardizer":
        mean = np.mean(x, axis=0)
        scale = np.std(x, axis=0, ddof=0)
        scale = np.where(scale < 1e-12, 1.0, scale)
        return cls(mean=mean, scale=scale)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.scale

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return z * self.scale + self.mean


def build_model(n_inputs: int, n_outputs: int, hidden: int, depth: int):
    import torch.nn as nn

    layers: List[nn.Module] = []
    width_in = n_inputs
    for _ in range(depth):
        layers.append(nn.Linear(width_in, hidden))
        layers.append(nn.SiLU())
        width_in = hidden
    layers.append(nn.Linear(width_in, n_outputs))
    return nn.Sequential(*layers)


def tensor_column_indices(
    mapping: Mapping[str, object],
    output_columns: Sequence[str],
) -> Dict[str, object]:
    index = {str(col): i for i, col in enumerate(output_columns)}
    result: Dict[str, object] = {}
    for key, value in mapping.items():
        if key == "positive_outputs":
            result[key] = [index[str(v)] for v in value if str(v) in index]
        else:
            result[key] = None if value is None else index[str(value)]
    return result


def physics_loss(
    pred_raw,
    output_scale,
    index_map: Mapping[str, object],
    balance_weight: float,
):
    import torch
    import torch.nn.functional as F

    zero = pred_raw.sum() * 0.0
    components: Dict[str, object] = {}
    active_components: List[object] = []

    def order_loss(high_key: str, low_key: str, label: str) -> None:
        hi = index_map.get(high_key)
        lo = index_map.get(low_key)
        if hi is None or lo is None:
            components[label] = zero
            return
        denom = torch.sqrt(
            output_scale[int(hi)] ** 2 + output_scale[int(lo)] ** 2
        ).clamp_min(1e-8)
        violation = (pred_raw[:, int(lo)] - pred_raw[:, int(hi)]) / denom
        value = torch.mean(F.relu(violation) ** 2)
        components[label] = value
        active_components.append(value)

    # Physiological ordering.
    order_loss("lv_edv", "lv_esv", "lv_edv_ge_esv")
    order_loss("rv_edv", "rv_esv", "rv_edv_ge_esv")
    order_loss("lv_peak_pressure", "lv_edp", "lv_peak_ge_edp")
    order_loss("rv_peak_pressure", "rv_edp", "rv_peak_ge_edp")

    # Positivity for volumes and non-derivative pressure biomarkers.
    positive_indices = list(index_map.get("positive_outputs", []))
    if positive_indices:
        idx = torch.tensor(positive_indices, device=pred_raw.device, dtype=torch.long)
        denom = output_scale[idx].clamp_min(1e-8)
        value = torch.mean(F.relu(-pred_raw[:, idx] / denom) ** 2)
        components["positive_outputs"] = value
        active_components.append(value)
    else:
        components["positive_outputs"] = zero

    # Optional closed-loop stroke-volume consistency.
    needed = [
        index_map.get("lv_edv"), index_map.get("lv_esv"),
        index_map.get("rv_edv"), index_map.get("rv_esv"),
    ]
    if balance_weight > 0 and all(v is not None for v in needed):
        lv_edv, lv_esv, rv_edv, rv_esv = map(int, needed)
        sv_lv = pred_raw[:, lv_edv] - pred_raw[:, lv_esv]
        sv_rv = pred_raw[:, rv_edv] - pred_raw[:, rv_esv]
        denom = torch.sqrt(
            output_scale[lv_edv] ** 2
            + output_scale[lv_esv] ** 2
            + output_scale[rv_edv] ** 2
            + output_scale[rv_esv] ** 2
        ).clamp_min(1e-8)
        value = balance_weight * torch.mean(((sv_lv - sv_rv) / denom) ** 2)
        components["stroke_volume_balance"] = value
        active_components.append(value)
    else:
        components["stroke_volume_balance"] = zero

    total = torch.stack(active_components).mean() if active_components else zero
    return total, components


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

@dataclass
class TrainingResult:
    mode: str
    fold: int
    best_epoch: int
    train_rows: int
    validation_rows: int
    test_rows: int
    macro_r2: float
    macro_rmse_standardized: float
    macro_mae_standardized: float
    constraint_metrics: Dict[str, float]
    history: Dict[str, List[float]]
    output_metrics: List[Dict[str, float]]
    test_indices: List[int]
    prediction_raw: np.ndarray
    truth_raw: np.ndarray


def r2_score_numpy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if denom <= 0:
        return float("nan")
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / denom)


def evaluate_constraint_metrics(
    pred_raw: np.ndarray,
    index_map: Mapping[str, object],
) -> Dict[str, float]:
    result: Dict[str, float] = {}

    def rate(high_key: str, low_key: str, label: str) -> None:
        hi = index_map.get(high_key)
        lo = index_map.get(low_key)
        if hi is None or lo is None:
            result[label] = float("nan")
        else:
            result[label] = float(
                np.mean(pred_raw[:, int(hi)] < pred_raw[:, int(lo)])
            )

    rate("lv_edv", "lv_esv", "lv_edv_esv_violation_rate")
    rate("rv_edv", "rv_esv", "rv_edv_esv_violation_rate")
    rate("lv_peak_pressure", "lv_edp", "lv_pressure_order_violation_rate")
    rate("rv_peak_pressure", "rv_edp", "rv_pressure_order_violation_rate")

    positive_indices = list(index_map.get("positive_outputs", []))
    if positive_indices:
        result["positive_output_violation_rate"] = float(
            np.mean(pred_raw[:, positive_indices] < 0)
        )
    else:
        result["positive_output_violation_rate"] = float("nan")

    needed = [
        index_map.get("lv_edv"), index_map.get("lv_esv"),
        index_map.get("rv_edv"), index_map.get("rv_esv"),
    ]
    if all(v is not None for v in needed):
        lv_edv, lv_esv, rv_edv, rv_esv = map(int, needed)
        sv_lv = pred_raw[:, lv_edv] - pred_raw[:, lv_esv]
        sv_rv = pred_raw[:, rv_edv] - pred_raw[:, rv_esv]
        denom = np.maximum(0.5 * (np.abs(sv_lv) + np.abs(sv_rv)), 1e-8)
        result["mean_relative_stroke_volume_mismatch"] = float(
            np.mean(np.abs(sv_lv - sv_rv) / denom)
        )
    else:
        result["mean_relative_stroke_volume_mismatch"] = float("nan")
    return result


def make_split(
    n: int,
    folds: int,
    fold_index: int,
    seed: int,
    validation_fraction: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.model_selection import KFold

    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    split_list = list(kf.split(np.arange(n)))
    if not (0 <= fold_index < len(split_list)):
        raise ValueError(f"fold-index must be in [0, {len(split_list)-1}]")

    trainval_idx, test_idx = split_list[fold_index]
    rng = np.random.default_rng(seed + 1000 + fold_index)
    shuffled = rng.permutation(trainval_idx)
    n_val = max(1, int(round(validation_fraction * len(shuffled))))
    val_idx = shuffled[:n_val]
    train_idx = shuffled[n_val:]
    if len(train_idx) < 10:
        raise ValueError("Training split is too small.")
    return train_idx, val_idx, test_idx


def train_one(
    X_raw: np.ndarray,
    Y_raw: np.ndarray,
    output_columns: Sequence[str],
    index_map: Mapping[str, object],
    mode: str,
    fold: int,
    args,
) -> TrainingResult:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    _timing_call_start = _timing_time.perf_counter()
    set_seed(args.seed + fold)
    train_idx, val_idx, test_idx = make_split(
        n=len(X_raw),
        folds=args.folds,
        fold_index=fold,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
    )

    x_scaler = Standardizer.fit(X_raw[train_idx])
    y_scaler = Standardizer.fit(Y_raw[train_idx])

    X_train = x_scaler.transform(X_raw[train_idx]).astype(np.float32)
    X_val = x_scaler.transform(X_raw[val_idx]).astype(np.float32)
    X_test = x_scaler.transform(X_raw[test_idx]).astype(np.float32)
    Y_train = y_scaler.transform(Y_raw[train_idx]).astype(np.float32)
    Y_val = y_scaler.transform(Y_raw[val_idx]).astype(np.float32)
    Y_test = y_scaler.transform(Y_raw[test_idx]).astype(np.float32)

    device = torch.device(
        args.device if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = build_model(
        n_inputs=X_train.shape[1],
        n_outputs=Y_train.shape[1],
        hidden=args.hidden,
        depth=args.depth,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_train),
            torch.from_numpy(Y_train),
        ),
        batch_size=min(args.batch_size, len(X_train)),
        shuffle=True,
        num_workers=0,
    )

    X_val_t = torch.from_numpy(X_val).to(device)
    Y_val_t = torch.from_numpy(Y_val).to(device)
    y_mean_t = torch.tensor(y_scaler.mean, dtype=torch.float32, device=device)
    y_scale_t = torch.tensor(y_scaler.scale, dtype=torch.float32, device=device)

    history = {
        "train_data_loss": [],
        "train_physics_loss": [],
        "validation_data_loss": [],
        "validation_physics_loss": [],
        "lambda_physics": [],
    }

    best_state = None
    best_epoch = -1
    best_score = float("inf")
    wait = 0

    _timing_training_start = _timing_time.perf_counter()
    for epoch in range(args.epochs):
        if mode == "baseline":
            lambda_now = 0.0
        else:
            if epoch < args.warmup_epochs:
                lambda_now = 0.0
            else:
                ramp = max(args.ramp_epochs, 1)
                lambda_now = args.lambda_physics * min(
                    1.0, (epoch - args.warmup_epochs + 1) / ramp
                )

        model.train()
        batch_data_losses: List[float] = []
        batch_phys_losses: List[float] = []

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)

            pred_std = model(xb)
            data_loss = F.mse_loss(pred_std, yb)
            pred_raw = pred_std * y_scale_t + y_mean_t
            phys_loss, _ = physics_loss(
                pred_raw=pred_raw,
                output_scale=y_scale_t,
                index_map=index_map,
                balance_weight=args.balance_weight,
            )
            total_loss = data_loss + lambda_now * phys_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            optimizer.step()

            batch_data_losses.append(float(data_loss.detach().cpu()))
            batch_phys_losses.append(float(phys_loss.detach().cpu()))

        model.eval()
        with torch.no_grad():
            val_pred_std = model(X_val_t)
            val_data = F.mse_loss(val_pred_std, Y_val_t)
            val_pred_raw = val_pred_std * y_scale_t + y_mean_t
            val_phys, _ = physics_loss(
                pred_raw=val_pred_raw,
                output_scale=y_scale_t,
                index_map=index_map,
                balance_weight=args.balance_weight,
            )
            # Monitor the final intended objective after the physics ramp.
            monitor_lambda = 0.0 if mode == "baseline" else args.lambda_physics
            validation_score = float(
                (val_data + monitor_lambda * val_phys).detach().cpu()
            )

        history["train_data_loss"].append(float(np.mean(batch_data_losses)))
        history["train_physics_loss"].append(float(np.mean(batch_phys_losses)))
        history["validation_data_loss"].append(float(val_data.detach().cpu()))
        history["validation_physics_loss"].append(float(val_phys.detach().cpu()))
        history["lambda_physics"].append(float(lambda_now))

        if validation_score < best_score - args.min_delta:
            best_score = validation_score
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            wait = 0
        elif epoch >= args.warmup_epochs:
            wait += 1

        if epoch >= args.warmup_epochs and wait >= args.patience:
            break

    _timing_training_end = _timing_time.perf_counter()
    if best_state is None:
        raise RuntimeError("Training did not produce a model checkpoint.")
    model.load_state_dict(best_state)
    model.eval()

    X_test_t = torch.from_numpy(X_test).to(device)
    with torch.no_grad():
        pred_std = model(X_test_t).cpu().numpy()

    pred_raw = y_scaler.inverse(pred_std)
    truth_raw = Y_raw[test_idx]

    output_metrics: List[Dict[str, float]] = []
    standardized_errors = pred_std - Y_test
    for j, col in enumerate(output_columns):
        output_metrics.append({
            "output": str(col),
            "r2": r2_score_numpy(truth_raw[:, j], pred_raw[:, j]),
            "rmse": float(np.sqrt(np.mean((pred_raw[:, j] - truth_raw[:, j]) ** 2))),
            "mae": float(np.mean(np.abs(pred_raw[:, j] - truth_raw[:, j]))),
            "rmse_standardized": float(
                np.sqrt(np.mean(standardized_errors[:, j] ** 2))
            ),
            "mae_standardized": float(
                np.mean(np.abs(standardized_errors[:, j]))
            ),
        })

    finite_r2 = [m["r2"] for m in output_metrics if np.isfinite(m["r2"])]
    macro_r2 = float(np.mean(finite_r2)) if finite_r2 else float("nan")

    _timing_call_end = _timing_time.perf_counter()
    _timing_rows.append({
        "mode": mode, "fold": fold, "epochs_executed": len(history["train_data_loss"]),
        "best_epoch_zero_based": best_epoch, "train_rows": len(train_idx),
        "validation_rows": len(val_idx), "test_rows": len(test_idx),
        "training_loop_seconds": _timing_training_end - _timing_training_start,
        "setup_seconds": _timing_training_start - _timing_call_start,
        "post_training_evaluation_seconds": _timing_call_end - _timing_training_end,
        "train_one_seconds": _timing_call_end - _timing_call_start,
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "device": str(device),
    })
    (args.outdir / "model3_timing_rows.json").write_text(json.dumps(_timing_rows, indent=2), encoding="utf-8")
    print("[timing] " + json.dumps(_timing_rows[-1]), flush=True)
    return TrainingResult(
        mode=mode,
        fold=fold,
        best_epoch=best_epoch,
        train_rows=len(train_idx),
        validation_rows=len(val_idx),
        test_rows=len(test_idx),
        macro_r2=macro_r2,
        macro_rmse_standardized=float(
            np.mean([m["rmse_standardized"] for m in output_metrics])
        ),
        macro_mae_standardized=float(
            np.mean([m["mae_standardized"] for m in output_metrics])
        ),
        constraint_metrics=evaluate_constraint_metrics(pred_raw, index_map),
        history=history,
        output_metrics=output_metrics,
        test_indices=[int(i) for i in test_idx],
        prediction_raw=pred_raw,
        truth_raw=truth_raw,
    )


# ---------------------------------------------------------------------------
# Saving and plotting
# ---------------------------------------------------------------------------

def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save_result(
    result: TrainingResult,
    output_columns: Sequence[str],
    destination: Path,
) -> None:
    destination.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(result.history).to_csv(
        destination / "training_history.csv", index=False
    )
    pd.DataFrame(result.output_metrics).to_csv(
        destination / "output_metrics.csv", index=False
    )

    pred_df = pd.DataFrame(
        result.prediction_raw,
        columns=[f"predicted::{c}" for c in output_columns],
    )
    true_df = pd.DataFrame(
        result.truth_raw,
        columns=[f"true::{c}" for c in output_columns],
    )
    combined = pd.concat(
        [
            pd.DataFrame({"row_index": result.test_indices}),
            true_df,
            pred_df,
        ],
        axis=1,
    )
    combined.to_csv(destination / "test_predictions.csv", index=False)

    payload = {
        "mode": result.mode,
        "fold": result.fold,
        "best_epoch": result.best_epoch,
        "train_rows": result.train_rows,
        "validation_rows": result.validation_rows,
        "test_rows": result.test_rows,
        "macro_r2": result.macro_r2,
        "macro_rmse_standardized": result.macro_rmse_standardized,
        "macro_mae_standardized": result.macro_mae_standardized,
        "constraint_metrics": result.constraint_metrics,
    }
    (destination / "summary.json").write_text(
        json.dumps(json_safe(payload), indent=2),
        encoding="utf-8",
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # One chart per figure.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(result.history["train_data_loss"], label="Training data loss")
    ax.plot(result.history["validation_data_loss"], label="Validation data loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Standardized MSE")
    ax.set_title(f"{result.mode.title()} model: data loss, fold {result.fold}")
    ax.set_yscale("log")
    ax.legend()
    fig.savefig(destination / "data_loss_curve.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    train_phys = np.asarray(result.history["train_physics_loss"], dtype=float)
    val_phys = np.asarray(result.history["validation_physics_loss"], dtype=float)
    ax.plot(train_phys, label="Training physics loss")
    ax.plot(val_phys, label="Validation physics loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Physics penalty")
    ax.set_title(f"{result.mode.title()} model: physics loss, fold {result.fold}")
    if np.any(train_phys > 0) or np.any(val_phys > 0):
        ax.set_yscale("symlog", linthresh=1e-10)
    else:
        ax.text(
            0.5, 0.5,
            "All monitored physics penalties were zero on this split.",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=10,
        )
    ax.legend()
    fig.savefig(destination / "physics_loss_curve.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    # Prefer LV EDV for a clinically interpretable scalar plot.
    target_index = 0
    for i, col in enumerate(output_columns):
        name = compact(col)
        if ("lv" in name or "leftventric" in name) and (
            "edv" in name or "enddiastolicvolume" in name
        ):
            target_index = i
            break

    target_name = str(output_columns[target_index])
    y_true = result.truth_raw[:, target_index]
    y_pred = result.prediction_raw[:, target_index]
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(y_true, y_pred, alpha=0.8)
    low = float(min(y_true.min(), y_pred.min()))
    high = float(max(y_true.max(), y_pred.max()))
    ax.plot([low, high], [low, high], linewidth=1.3)
    ax.set_xlabel("Simulator output")
    ax.set_ylabel("Neural surrogate prediction")
    ax.set_title(
        f"{result.mode.title()} model, fold {result.fold}\n"
        f"{target_name}; $R^2$={r2_score_numpy(y_true, y_pred):.3f}"
    )
    ax.grid(True, linewidth=0.5, alpha=0.35)
    fig.savefig(destination / "predicted_vs_true.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def aggregate_results(
    results: Sequence[TrainingResult],
    destination: Path,
) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    for result in results:
        row: Dict[str, object] = {
            "mode": result.mode,
            "fold": result.fold,
            "macro_r2": result.macro_r2,
            "macro_rmse_standardized": result.macro_rmse_standardized,
            "macro_mae_standardized": result.macro_mae_standardized,
        }
        row.update(result.constraint_metrics)
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(destination / "fold_summary.csv", index=False)

    summary = (
        table.groupby("mode", as_index=False)
        .agg(
            mean_macro_r2=("macro_r2", "mean"),
            sd_macro_r2=("macro_r2", "std"),
            mean_macro_rmse_standardized=("macro_rmse_standardized", "mean"),
            mean_macro_mae_standardized=("macro_mae_standardized", "mean"),
        )
    )
    summary.to_csv(destination / "model_comparison.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(summary["mode"], summary["mean_macro_r2"])
    ax.set_ylabel("Mean macro $R^2$")
    ax.set_title("Data-only versus physics-informed neural surrogate")
    for i, value in enumerate(summary["mean_macro_r2"]):
        ax.text(i, value, f"{value:.3f}", ha="center", va="bottom")
    fig.savefig(destination / "macro_r2_comparison.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    violation_columns = [
        "lv_edv_esv_violation_rate",
        "rv_edv_esv_violation_rate",
        "lv_pressure_order_violation_rate",
        "rv_pressure_order_violation_rate",
        "positive_output_violation_rate",
    ]
    available = [
        c for c in violation_columns
        if c in table.columns and table[c].notna().any()
    ]
    if available:
        long_rows = []
        means = table.groupby("mode")[available].mean(numeric_only=True)
        for mode in means.index:
            for metric in available:
                long_rows.append({
                    "mode": mode,
                    "metric": metric,
                    "value": means.loc[mode, metric],
                })
        long_df = pd.DataFrame(long_rows)

        fig, ax = plt.subplots(figsize=(10, 5.5))
        modes = list(means.index)
        x = np.arange(len(available))
        width = 0.8 / max(len(modes), 1)
        for i, mode in enumerate(modes):
            values = [
                float(means.loc[mode, metric]) for metric in available
            ]
            ax.bar(
                x + (i - (len(modes)-1)/2) * width,
                values,
                width,
                label=mode,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(available, rotation=25, ha="right")
        ax.set_ylabel("Violation rate")
        ax.set_title("Physiological constraint violations on held-out simulations")
        ax.legend()
        fig.savefig(
            destination / "constraint_violation_comparison.png",
            dpi=250,
            bbox_inches="tight",
        )
        plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train a physics-informed multi-output neural surrogate."
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=Path("model3_results"))
    parser.add_argument(
        "--mode",
        choices=("baseline", "physics", "both"),
        default="both",
    )
    parser.add_argument("--constraint-map", type=Path, default=None)
    parser.add_argument("--inspect-only", action="store_true")

    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--fold-index", type=int, default=0)
    parser.add_argument("--all-folds", action="store_true")
    parser.add_argument("--validation-fraction", type=float, default=0.15)

    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--patience", type=int, default=150)
    parser.add_argument("--min-delta", type=float, default=1e-6)

    parser.add_argument("--lambda-physics", type=float, default=0.10)
    parser.add_argument("--warmup-epochs", type=int, default=150)
    parser.add_argument("--ramp-epochs", type=int, default=250)
    parser.add_argument(
        "--balance-weight",
        type=float,
        default=0.0,
        help=(
            "Weight for LV/RV stroke-volume balance inside the physics loss. "
            "Keep at 0 initially; enable only after checking the simulation assumptions."
        ),
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--device",
        default="auto",
        help="'auto', 'cpu', 'cuda', or another torch device string.",
    )
    args = parser.parse_args()
    import importlib.metadata as _timing_metadata
    import torch as _timing_torch
    _timing_environment = {
        "python": _timing_sys.version,
        "platform": _timing_platform.platform(),
        "processor": _timing_platform.processor(),
        "cpu_count": _timing_os.cpu_count(),
        "versions": {p: _timing_metadata.version(p) for p in ("numpy", "scipy", "scikit-learn", "pandas", "matplotlib", "joblib", "torch")},
        "torch_num_threads": _timing_torch.get_num_threads(),
        "torch_num_interop_threads": _timing_torch.get_num_interop_threads(),
        "torch_config": _timing_torch.__config__.show(),
        "environment": {k: _timing_os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONDONTWRITEBYTECODE", "PYTHONIOENCODING")},
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "timing_environment.json").write_text(json.dumps(_timing_environment, indent=2), encoding="utf-8")

    if args.folds < 2:
        raise ValueError("--folds must be at least 2.")
    if not 0 < args.validation_fraction < 0.5:
        raise ValueError("--validation-fraction must be between 0 and 0.5.")
    if args.lambda_physics < 0:
        raise ValueError("--lambda-physics cannot be negative.")

    args.outdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        p_path, o_path = resolve_dataset(args.source.resolve(), Path(td))
        params, outputs = load_tables(p_path, o_path)

    print(f"[data] parameters: {p_path}")
    print(f"[data] outputs:    {o_path}")
    print(f"[data] samples:    {len(params)}")
    print(f"[data] inputs:     {params.shape[1]}")
    print(f"[data] outputs:    {outputs.shape[1]}")

    detected = detect_constraint_columns(list(outputs.columns))
    override = load_constraint_override(args.constraint_map)
    mapping = merge_constraint_mapping(
        detected=detected,
        override=override,
        output_columns=list(outputs.columns),
    )
    index_map = tensor_column_indices(mapping, list(outputs.columns))

    print("\n[outputs]")
    for col in outputs.columns:
        print(f"  - {col}")
    print("\n[constraint mapping]")
    print(json.dumps(mapping, indent=2))

    (args.outdir / "detected_constraint_mapping.json").write_text(
        json.dumps(mapping, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame({"input_column": params.columns}).to_csv(
        args.outdir / "input_columns.csv", index=False
    )
    pd.DataFrame({"output_column": outputs.columns}).to_csv(
        args.outdir / "output_columns.csv", index=False
    )

    if args.inspect_only:
        print("\nInspection complete. Edit the mapping JSON if needed, then train.")
        return 0

    X_raw = params.to_numpy(dtype=np.float64)
    Y_raw = outputs.to_numpy(dtype=np.float64)
    folds_to_run = list(range(args.folds)) if args.all_folds else [args.fold_index]
    modes = ["baseline", "physics"] if args.mode == "both" else [args.mode]

    results: List[TrainingResult] = []
    for fold in folds_to_run:
        for mode in modes:
            print(f"\n[train] mode={mode}, fold={fold}")
            result = train_one(
                X_raw=X_raw,
                Y_raw=Y_raw,
                output_columns=list(outputs.columns),
                index_map=index_map,
                mode=mode,
                fold=fold,
                args=args,
            )
            results.append(result)
            destination = args.outdir / mode / f"fold_{fold}"
            save_result(result, list(outputs.columns), destination)
            print(
                f"[result] macro R2={result.macro_r2:.4f}, "
                f"standardized RMSE={result.macro_rmse_standardized:.4f}, "
                f"best epoch={result.best_epoch}"
            )
            print("[constraints]")
            for key, value in result.constraint_metrics.items():
                print(f"  {key}: {value}")

    aggregate_results(results, args.outdir)
    print(f"\nSaved results to: {args.outdir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
