"""Time prediction for the full-input paper GP on a single CPU thread."""

import json
import platform
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
PROJECT = RESULTS.parent.parent
sys.path.insert(0, str(PROJECT / "scripts"))
from exp_revision_realdata import make_gp


def benchmark():
    data = RESULTS / "_runtime" / "data" / "fourchamber"
    x = pd.read_csv(data / "parameters.csv").to_numpy(dtype=float)
    y = pd.read_csv(data / "outputs.csv")["EDV,lv"].to_numpy(dtype=float)
    assert x.shape == (407, 45) and y.shape == (407,)
    train, test = next(KFold(n_splits=5, shuffle=True, random_state=42).split(x))
    with threadpool_limits(limits=1):
        start = perf_counter()
        scaler = StandardScaler().fit(x[train])
        gp = make_gp(45, False, 0).fit(scaler.transform(x[train]), y[train])
        fit_seconds = perf_counter() - start

        def predict(rows):
            return gp.predict(scaler.transform(x[rows]), return_std=True)

        for i in range(30):
            predict(test[i % len(test) : i % len(test) + 1])
        predict(test)

        def time_group(group_count, calls_per_group, batch):
            times = []
            for _ in range(group_count):
                start = perf_counter()
                for j in range(calls_per_group):
                    i = j % len(test)
                    predict(test if batch else test[i : i + 1])
                times.append((perf_counter() - start) * 1000 / calls_per_group)
            return times

        single = time_group(10, 200, False)
        batch = time_group(10, 100, True)

    result = {
        "model": "Full 45-input isotropic Matérn-5/2 + white noise, paper hyperparameter settings",
        "split": "First outer fold of shuffled five-fold CV, seed 42",
        "train_rows": len(train),
        "batch_rows": len(test),
        "fit_seconds": fit_seconds,
        "predict_single_ms_median": median(single),
        "predict_82_ms_median": median(batch),
        "predict_single_ms_group_means": single,
        "predict_82_ms_group_means": batch,
        "prediction_scope": "Input standardization plus predictive mean and SD; model already fitted; file I/O excluded",
        "repeat_group_count": 10,
        "calls_per_single_group": 200,
        "calls_per_batch_group": 100,
        "blas_threads": 1,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
    }
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    (HERE / "gp_runtime.json").write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    benchmark()
