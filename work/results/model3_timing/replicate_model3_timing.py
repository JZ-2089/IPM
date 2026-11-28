"""Faithful, timing-only replication of the saved five-fold Model 3 experiment.

Run from the project directory using its scientific runtime. All generated files
stay beside this script; the canonical source, data and prior results are read-only.
"""
from __future__ import annotations

import datetime as dt
import difflib
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
SOURCE = ROOT / "scripts/train_physics_informed_fourchamber_surrogate.py"
CANONICAL = ROOT / "work/results/model3_fivefold"
DATA = ROOT / "work/results/_runtime/data/fourchamber"
OUT = HERE / "replication_outputs"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_json(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")

def snapshot():
    paths = [SOURCE, ROOT / "run_windows.ps1", ROOT / "work/results/verification_report.json",
             DATA / "parameters.csv", DATA / "outputs.csv"]
    paths.extend(sorted(p for p in CANONICAL.rglob("*") if p.is_file()))
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}

started = dt.datetime.now(dt.timezone.utc).isoformat()
before = snapshot()
write_json("protected_inputs_before.json", before)
verification = json.loads((ROOT / "work/results/verification_report.json").read_text())
pair = verification["pair_reports"][0]
assert pair["status"] == "ok" and pair["aligned_rows"]
assert (pair["n_samples_parameters"], pair["n_samples_outputs"],
        pair["n_parameter_columns"], pair["n_output_columns"]) == (407, 407, 45, 20)
assert before[(DATA / "parameters.csv").relative_to(ROOT).as_posix()] == "3b3caf645b57a62bf9b21fa6994e9ef75532671e85ac7988901a1f739f376dc3"
assert before[(DATA / "outputs.csv").relative_to(ROOT).as_posix()] == "24027f80f6ff283dab51c332af22e3591031a6101bb135d6a86357c0f78eb3a9"

original = SOURCE.read_text(encoding="utf-8")
instrumented = original
insertions = [
    ("import argparse\n", "import argparse\nimport time as _timing_time\nimport os as _timing_os\nimport platform as _timing_platform\nimport sys as _timing_sys\n_timing_rows = []\n"),
    ("    set_seed(args.seed + fold)\n", "    _timing_call_start = _timing_time.perf_counter()\n    set_seed(args.seed + fold)\n"),
    ("    for epoch in range(args.epochs):\n", "    _timing_training_start = _timing_time.perf_counter()\n    for epoch in range(args.epochs):\n"),
    ("    if best_state is None:\n", "    _timing_training_end = _timing_time.perf_counter()\n    if best_state is None:\n"),
    ("    return TrainingResult(\n", '''    _timing_call_end = _timing_time.perf_counter()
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
'''),
    ("    args = parser.parse_args()\n", '''    args = parser.parse_args()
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
'''),
]
for old, new in insertions:
    assert instrumented.count(old) == 1, f"Non-unique instrumentation anchor: {old!r}"
    instrumented = instrumented.replace(old, new)

instrumented_path = HERE / "train_model3_timing_instrumented.py"
instrumented_path.write_text(instrumented, encoding="utf-8")
compile(instrumented, str(instrumented_path), "exec")
(HERE / "timing_instrumentation.diff").write_text("".join(difflib.unified_diff(
    original.splitlines(keepends=True), instrumented.splitlines(keepends=True),
    fromfile="canonical/train_physics_informed_fourchamber_surrogate.py",
    tofile="timing/train_model3_timing_instrumented.py")), encoding="utf-8")

command = [sys.executable, "-u", str(instrumented_path), "--source", str(DATA.parent),
           "--outdir", str(OUT), "--mode", "both", "--all-folds", "--folds", "5",
           "--epochs", "300", "--warmup-epochs", "40", "--ramp-epochs", "80",
           "--lambda-physics", "0.10", "--patience", "60", "--seed", "7", "--device", "cpu"]
env = os.environ.copy()
env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
ledger = [{"action": "compile timing-only instrumented source", "exit_code": 0},
          {"action": "canonical data SHA256 and saved integrity assertions", "exit_code": 0}]
write_json("command_ledger.json", ledger + [{"command": command, "status": "running"}])
t0 = time.perf_counter()
with (HERE / "replication_stdout_stderr.log").open("w", encoding="utf-8") as log:
    process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
process_seconds = time.perf_counter() - t0
ledger.append({"command": command, "exit_code": process.returncode, "elapsed_seconds": process_seconds})
write_json("command_ledger.json", ledger)
assert process.returncode == 0, "Timing replication failed; inspect replication_stdout_stderr.log"

import numpy as np
import pandas as pd
rows = json.loads((OUT / "model3_timing_rows.json").read_text())
assert len(rows) == 10
comparisons = []
for mode in ("baseline", "physics"):
    for fold in range(5):
        left = CANONICAL / mode / f"fold_{fold}"
        right = OUT / mode / f"fold_{fold}"
        checks = {}
        for name in ("training_history.csv", "test_predictions.csv", "output_metrics.csv"):
            ldf, rdf = pd.read_csv(left / name), pd.read_csv(right / name)
            checks[name] = {"byte_identical": digest(left / name) == digest(right / name),
                           "dataframe_exact": ldf.equals(rdf), "shape": list(ldf.shape)}
            assert ldf.equals(rdf), f"Non-identical replication: {mode}/{fold}/{name}"
        ls, rs = json.loads((left / "summary.json").read_text()), json.loads((right / "summary.json").read_text())
        checks["summary.json"] = {"object_exact": ls == rs}
        assert ls == rs
        comparisons.append({"mode": mode, "fold": fold, "checks": checks})

after = snapshot()
write_json("protected_inputs_after.json", after)
assert before == after, "Protected originals changed"
pd.DataFrame(rows).to_csv(HERE / "fold_timings.csv", index=False)
summary = {}
for mode in ("baseline", "physics"):
    subset = [r for r in rows if r["mode"] == mode]
    times = np.array([r["training_loop_seconds"] for r in subset])
    summary[mode] = {
        "n_fits": len(subset), "epochs_executed": [r["epochs_executed"] for r in subset],
        "best_epochs_zero_based": [r["best_epoch_zero_based"] for r in subset],
        "training_loop_seconds_mean": float(times.mean()),
        "training_loop_seconds_sd_sample": float(times.std(ddof=1)),
        "training_loop_seconds_median": float(np.median(times)),
        "training_loop_seconds_min": float(times.min()),
        "training_loop_seconds_max": float(times.max()),
        "training_loop_seconds_total": float(times.sum()),
        "train_one_seconds_total": sum(r["train_one_seconds"] for r in subset),
    }
environment = json.loads((OUT / "timing_environment.json").read_text())
report = {
    "status": "PASS", "started_utc": started,
    "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    "purpose": "New timing-only replication; not a reconstruction of unrecorded original wall time.",
    "canonical_source_sha256": digest(SOURCE),
    "instrumented_source_sha256": digest(instrumented_path),
    "protected_original_file_count": len(before), "protected_originals_unchanged": before == after,
    "training_loop_scope": "Epoch loop only: minibatch forward/backpropagation/AdamW steps, validation, checkpoint cloning, early-stop checks. Excludes data scaling, model/optimizer initialization, final checkpoint restoration/test inference, CSV/plot export and imports.",
    "train_one_scope": "From immediately before RNG seeding through data splitting/scaling, model/optimizer creation, epoch loop, checkpoint restoration/test inference and metric calculation; excludes TrainingResult construction and CSV/plot export.",
    "process_scope": "External subprocess elapsed including imports, loading, all ten sequential fits, inference, CSV exports and all original plotting/aggregation.",
    "full_subprocess_elapsed_seconds": process_seconds,
    "training_loop_all_fits_seconds": sum(r["training_loop_seconds"] for r in rows),
    "fit_order": [{"fold": r["fold"], "mode": r["mode"]} for r in rows],
    "summary": summary, "folds": rows, "parity_checks": comparisons,
    "environment": environment,
    "hardware": json.loads((HERE / "hardware.json").read_text(encoding="utf-8-sig")),
    "limitations": ["One timing replicate per fold/mode; no timing confidence intervals or formal speed comparison.",
                    "Both modes compute the diagnostic physics loss in the original implementation, including baseline.",
                    "The first fit includes cold initialization costs in setup; these are outside training-loop timings.",
                    "No GPU or external full-order simulator was timed in this experiment."]
}
log_text = (HERE / "replication_stdout_stderr.log").read_text(encoding="utf-8")
report["warning_lines"] = [line for line in log_text.splitlines() if any(s in line.lower() for s in ("warning", "convergence", "traceback"))]
ledger.append({"action": "ten-fold history/prediction/output-metric/summary exact parity plus protected-input verification", "exit_code": 0})
write_json("command_ledger.json", ledger)
write_json("model3_timing_audit.json", report)
print(json.dumps({"status": report["status"], "process_seconds": process_seconds,
                  "summary": summary, "exact_parity_all_ten": True}, indent=2))
