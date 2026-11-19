"""
Revision experiments for the cardiac-emulation manuscript (reviewer points 2 and 3
plus the baseline / reproducibility minor points).

Run this on the REAL Four-Chamber Electromechanics training data
(Strocchi et al., 2022; Zenodo 10.5281/zenodo.7405335).

    python exp_revision_realdata.py --data "./work/results/_runtime/data/fourchamber" --out results_revision

The folder must contain parameters.csv and outputs.csv (row-aligned records).
Everything the script prints is also written to <out>/results_log.txt, and every
table is saved as a CSV in <out>.

PART A - forward emulation (reviewer point 3 + minor points)
  * 5-fold shuffled CV (seed 42, as in the manuscript); --repeats > 1 adds
    further shuffles (seed 43, 44, ...) for a better-powered paired test.
  * Scaling and mutual-information (MI) screening are refitted inside every
    training fold.
  * GP retained-set sweep k in {4, 8, 16, 24, 32, 45}, each with BOTH an
    isotropic and an ARD Matern-5/2 kernel, so input count and kernel family
    are no longer confounded (includes the missing ARD-on-45 model).
  * Baselines (ridge, gradient boosting, random forest) with the manuscript's
    fixed settings AND tuned in an inner 3-fold loop; Bayesian ridge gives
    predictive intervals for a linear baseline.
  * GP optimiser restarts (--restarts, default 3; use 0 to reproduce the
    manuscript's single-start fits); fitted length-scales and noise saved.
  * Paired tests across folds (GP vs ridge, ARD vs isotropic, ...).
  * Selected inputs per fold and ARD length-scale ranking (compare these with
    the Sobol indices in Strocchi et al. 2023).

PART B - conditional inverse recovery (reviewer point 2)
  * ALL held-out records of the 80/20 split (82 of 407), not 40.
  * Observation noise from 0 up to 50% of the EDV SD, bracketing the emulator's
    own predictive SD (about 27% of the EDV SD), so the noise level can matter.
  * Prior-only baselines: the MAE you get with NO observation at all (grid
    midpoint, and training-set mean of the parameter).
  * Clopper-Pearson 95% intervals for coverage.
  * How often the posterior mode sits on the edge of the grid, and how often the
    true value lies outside the grid.
  * Two grid definitions: 1st-99th percentile (manuscript) and full range.

Add --quick for a fast smoke test (about 5 minutes) before the full run
(roughly 30-90 minutes depending on the CPU; use --jobs to parallelise folds).
"""

import argparse
import math
import os
import platform
import re
import sys
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import scipy
import scipy.stats as st
import sklearn
from joblib import Parallel, delayed
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import BayesianRidge, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler

Z95 = 1.959963985
TEST_FRAC = 0.20


# --------------------------------------------------------------------------- utils

class Tee:
    """Write everything printed to the console into a log file as well."""

    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.o = sys.stdout

    def write(self, s):
        self.o.write(s)
        self.f.write(s)

    def flush(self):
        self.o.flush()
        self.f.flush()


def quiet():
    if os.environ.get("FOURCHAMBER_AUDIT_WARNINGS") == "1":
        warnings.simplefilter("always")
        os.environ["PYTHONWARNINGS"] = "always"
        return
    warnings.filterwarnings("ignore")
    os.environ["PYTHONWARNINGS"] = "ignore"


def make_gp(n_dim, ard, restarts, seed=0):
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * Matern(length_scale=np.ones(n_dim if ard else 1),
                       length_scale_bounds=(1e-2, 1e5), nu=2.5)
              + WhiteKernel(1e-2, (1e-8, 1e1)))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                    n_restarts_optimizer=restarts,
                                    random_state=seed)


def kernel_hypers(gp):
    k = gp.kernel_
    return dict(const=float(k.k1.k1.constant_value),
                ls=np.atleast_1d(k.k1.k2.length_scale).astype(float).tolist(),
                noise=float(k.k2.noise_level))


def metrics(y, mu, sd=None):
    err = y - mu
    m = {"RMSE": float(np.sqrt(np.mean(err ** 2))),
         "MAE": float(np.mean(np.abs(err))),
         "R2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2))}
    if sd is not None:
        lo, hi = mu - Z95 * sd, mu + Z95 * sd
        m["Cov95"] = float(np.mean((y >= lo) & (y <= hi)))
        m["Width95"] = float(np.mean(hi - lo))
    return m


def clopper_pearson(k, n, alpha=0.05):
    lo = 0.0 if k == 0 else st.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else st.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


# --------------------------------------------------------------------------- data

def load(folder, target, invert):
    P = pd.read_csv(os.path.join(folder, "parameters.csv"))
    O = pd.read_csv(os.path.join(folder, "outputs.csv"))
    if len(P) != len(O):
        raise SystemExit(f"row mismatch: {len(P)} parameters vs {len(O)} outputs")
    ok = P.notna().all(axis=1) & O.notna().all(axis=1)
    P, O = P[ok].reset_index(drop=True), O[ok].reset_index(drop=True)
    P = P.select_dtypes("number")
    O = O.select_dtypes("number")
    print(f"{int(ok.sum())} complete records; {P.shape[1]} numeric parameters, "
          f"{O.shape[1]} numeric outputs")

    if target is None:
        cand = [c for c in O.columns if "edv" in c.lower() and "lv" in c.lower()]
        if not cand:
            raise SystemExit("could not find an EDV_lv column; use --target. "
                             f"Output columns: {list(O.columns)}")
        if len(cand) > 1:
            print(f"WARNING several EDV/LV columns {cand}; using {cand[0]}. "
                  "Override with --target if this is wrong.")
        target = cand[0]
    y = O[target].values.astype(float)

    if invert is None:
        pat = re.compile(r"(^|[^a-z])a_?v([^a-z]|$)", re.I)
        cand = [c for c in P.columns if pat.search(c)]
        if cand:
            invert = cand[0]
            if len(cand) > 1:
                print(f"WARNING several a_v-like columns {cand}; using {invert}.")
        else:
            mi = mutual_info_regression(P.values, y, random_state=0)
            invert = P.columns[int(np.argmax(mi))]
            print("WARNING no a_v-like column found; falling back to the input "
                  f"with the highest MI with the target: {invert}. "
                  "Pass --invert-param to choose explicitly.")
    print(f"target = {target}   inverted parameter = {invert}")
    return P, y, target, invert


# --------------------------------------------------------------------------- PART A

def run_fold(rep, fold, tr, te, X, y, cols, a):
    """One CV fold. Returns metric records, GP hyper-parameter records, selection."""
    out, hyp = [], []
    p = X.shape[1]
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    sc = StandardScaler().fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    mi = mutual_info_regression(Xtr, ytr, random_state=0)
    order = np.argsort(mi)[::-1]
    unit = f"r{rep}f{fold}"

    def add(model, k, mu, sd, secs):
        out.append(dict(unit=unit, rep=rep, fold=fold, model=model, k=k,
                        secs=secs, **metrics(yte, mu, sd)))

    # mean baseline
    m = DummyRegressor().fit(Ztr, ytr)
    add("Mean predictor", p, m.predict(Zte), None, 0.0)

    sets = {"all45": np.arange(p), "top8": order[:8]}
    for fs, idx in sets.items():
        k = len(idx)
        t = time.time(); m = RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(Ztr[:, idx], ytr)
        add(f"Ridge [{fs}]", k, m.predict(Zte[:, idx]), None, time.time() - t)

        t = time.time(); m = BayesianRidge().fit(Ztr[:, idx], ytr)
        mu, sd = m.predict(Zte[:, idx], return_std=True)
        add(f"BayesianRidge [{fs}]", k, mu, sd, time.time() - t)

        t = time.time()
        m = GradientBoostingRegressor(n_estimators=300, learning_rate=0.03,
                                      max_depth=2, random_state=0).fit(Ztr[:, idx], ytr)
        add(f"GradBoost-fixed [{fs}]", k, m.predict(Zte[:, idx]), None, time.time() - t)

        t = time.time()
        m = RandomForestRegressor(n_estimators=500, random_state=0,
                                  n_jobs=1).fit(Ztr[:, idx], ytr)
        add(f"RandForest-fixed [{fs}]", k, m.predict(Zte[:, idx]), None, time.time() - t)

        if a.tune:
            t = time.time()
            g = GridSearchCV(GradientBoostingRegressor(random_state=0),
                             {"n_estimators": [200, 500], "learning_rate": [0.03, 0.1],
                              "max_depth": [2, 3, 4]}, cv=3,
                             scoring="neg_root_mean_squared_error", n_jobs=1)
            g.fit(Ztr[:, idx], ytr)
            add(f"GradBoost-tuned [{fs}]", k, g.predict(Zte[:, idx]), None, time.time() - t)

            t = time.time()
            g = GridSearchCV(RandomForestRegressor(n_estimators=500, random_state=0,
                                                   n_jobs=1),
                             {"max_features": [0.2, 0.5, 1.0], "min_samples_leaf": [1, 3]},
                             cv=3, scoring="neg_root_mean_squared_error", n_jobs=1)
            g.fit(Ztr[:, idx], ytr)
            add(f"RandForest-tuned [{fs}]", k, g.predict(Zte[:, idx]), None, time.time() - t)

    # GP retained-set sweep, isotropic and ARD at every k
    for k in a.k_list:
        idx = order[:k] if k < p else np.arange(p)
        for ard in (False, True):
            if k == p and ard and a.skip_ard45:
                continue
            name = f"GP-{'ARD' if ard else 'iso'} [k={k}]"
            t = time.time()
            gp = make_gp(len(idx), ard, a.restarts).fit(Ztr[:, idx], ytr)
            mu, sd = gp.predict(Zte[:, idx], return_std=True)
            add(name, k, mu, sd, time.time() - t)
            h = kernel_hypers(gp)
            hyp.append(dict(unit=unit, model=name, k=k, noise=h["noise"],
                            const=h["const"],
                            names=[cols[i] for i in idx], ls=h["ls"]))

    sel = dict(unit=unit, top16=[cols[i] for i in order[:16]])
    return out, hyp, sel


def paired(df, a, b, label):
    pv = df.pivot(index="unit", columns="model", values="RMSE")
    if a not in pv or b not in pv:
        return None
    d = (pv[a] - pv[b]).dropna()
    n = len(d)
    if n < 2:
        return None
    mean, sd = d.mean(), d.std(ddof=1)
    se = sd / math.sqrt(n)
    tcrit = st.t.ppf(0.975, n - 1)
    t, pt = st.ttest_rel(pv[a].loc[d.index], pv[b].loc[d.index])
    try:
        pw = st.wilcoxon(d).pvalue
    except Exception:
        pw = float("nan")
    return dict(comparison=label, A=a, B=b, n_units=n, mean_diff_A_minus_B=mean,
                sd_diff=sd, ci_lo=mean - tcrit * se, ci_hi=mean + tcrit * se,
                t=t, p_ttest=pt, p_wilcoxon=pw)


def part_a(X, y, cols, a, outdir):
    p = X.shape[1]
    print("\n" + "=" * 78)
    print("PART A  forward emulation of the target")
    print("=" * 78)
    print(f"k sweep = {a.k_list}; GP restarts = {a.restarts}; tuned baselines = "
          f"{a.tune}; repeats = {a.repeats}; jobs = {a.jobs}")

    tasks = []
    for rep in range(a.repeats):
        kf = KFold(n_splits=5, shuffle=True, random_state=42 + rep)
        for fold, (tr, te) in enumerate(kf.split(X)):
            tasks.append((rep, fold, tr, te))
    t0 = time.time()
    res = Parallel(n_jobs=a.jobs, verbose=5)(
        delayed(run_fold)(rep, fold, tr, te, X, y, cols, a)
        for rep, fold, tr, te in tasks)
    print(f"Part A finished in {(time.time() - t0) / 60:.1f} min")

    recs = [r for o, _, _ in res for r in o]
    hyps = [h for _, hh, _ in res for h in hh]
    sels = [s for _, _, s in res]
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(outdir, "A_cv_long.csv"), index=False)

    g = df.groupby("model", sort=False)
    summ = pd.DataFrame({
        "k": g["k"].first(),
        "RMSE_mean": g["RMSE"].mean(), "RMSE_sd": g["RMSE"].std(ddof=1),
        "MAE_mean": g["MAE"].mean(), "MAE_sd": g["MAE"].std(ddof=1),
        "R2_mean": g["R2"].mean(), "R2_sd": g["R2"].std(ddof=1),
        "Cov95_mean": g["Cov95"].mean(), "Cov95_sd": g["Cov95"].std(ddof=1),
        "Width95_mean": g["Width95"].mean(), "Width95_sd": g["Width95"].std(ddof=1),
        "fit_secs": g["secs"].mean(),
    })
    summ.to_csv(os.path.join(outdir, "A_table9_revised.csv"))
    print("\nFive-fold results (mean +- SD over folds"
          + (f" and {a.repeats} repeats" if a.repeats > 1 else "") + ")")
    print(f"{'model':<28}{'k':>4}{'RMSE':>16}{'MAE':>16}{'R2':>14}"
          f"{'Cov95':>10}{'Width95':>10}")
    for name, r in summ.iterrows():
        cov = f"{r.Cov95_mean:>10.3f}" if not np.isnan(r.Cov95_mean) else f"{'-':>10}"
        wid = f"{r.Width95_mean:>10.2f}" if not np.isnan(r.Width95_mean) else f"{'-':>10}"
        print(f"{name:<28}{int(r.k):>4}{r.RMSE_mean:>9.3f}+-{r.RMSE_sd:<5.3f}"
              f"{r.MAE_mean:>9.3f}+-{r.MAE_sd:<5.3f}{r.R2_mean:>8.3f}+-{r.R2_sd:<4.3f}"
              f"{cov}{wid}")

    # k-sweep table: iso vs ARD side by side
    sw = []
    for k in a.k_list:
        row = {"k": k}
        for kind in ("iso", "ARD"):
            nm = f"GP-{kind} [k={k}]"
            if nm in summ.index:
                row[f"{kind}_RMSE"] = summ.loc[nm, "RMSE_mean"]
                row[f"{kind}_RMSE_sd"] = summ.loc[nm, "RMSE_sd"]
                row[f"{kind}_Cov95"] = summ.loc[nm, "Cov95_mean"]
                row[f"{kind}_Width95"] = summ.loc[nm, "Width95_mean"]
        sw.append(row)
    sw = pd.DataFrame(sw)
    sw.to_csv(os.path.join(outdir, "A_k_sweep.csv"), index=False)
    print("\nGP retained-set sweep (same kernel family compared at every k)")
    print(sw.round(3).to_string(index=False))

    # paired tests
    comps = [
        ("GP-iso[45] vs Ridge[all45]  (paper's headline comparison)",
         "GP-iso [k=45]", "Ridge [all45]"),
        ("GP-ARD[8] vs Ridge[top8]",
         "GP-ARD [k=8]", "Ridge [top8]"),
        ("GP-iso[45] vs GP-ARD[8]  (what the paper called 'cost of screening')",
         "GP-iso [k=45]", "GP-ARD [k=8]"),
        ("GP-iso[8] vs GP-ARD[8]  (kernel effect at fixed input set)",
         "GP-iso [k=8]", "GP-ARD [k=8]"),
        ("GP-iso[45] vs GP-iso[8]  (screening effect at fixed kernel)",
         "GP-iso [k=45]", "GP-iso [k=8]"),
        ("GP-ARD[45] vs GP-ARD[8]  (screening effect at fixed ARD kernel)",
         "GP-ARD [k=45]", "GP-ARD [k=8]"),
        ("GP-iso[45] vs GradBoost-tuned[all45]",
         "GP-iso [k=45]", "GradBoost-tuned [all45]"),
        ("GP-iso[45] vs RandForest-tuned[all45]",
         "GP-iso [k=45]", "RandForest-tuned [all45]"),
    ]
    rows = [paired(df, a_, b_, lab) for lab, a_, b_ in comps]
    pt = pd.DataFrame([r for r in rows if r])
    pt.to_csv(os.path.join(outdir, "A_paired_tests.csv"), index=False)
    print("\nPaired RMSE differences (A - B); negative = A better. "
          "Units are CV folds (not independent; indicative only)")
    for r in pt.itertuples():
        print(f"  {r.comparison}\n    n={r.n_units}  diff={r.mean_diff_A_minus_B:+.3f} mL "
              f"(95% CI {r.ci_lo:+.3f}..{r.ci_hi:+.3f})  paired-t p={r.p_ttest:.4f}  "
              f"Wilcoxon p={r.p_wilcoxon:.4f}")

    # selected inputs
    cnt = {}
    for s in sels:
        for nme in s["top16"][:8]:
            cnt[nme] = cnt.get(nme, 0) + 1
    sel_df = pd.DataFrame(sorted(cnt.items(), key=lambda x: -x[1]),
                          columns=["input", f"times_in_top8_of_{len(sels)}_units"])
    sel_df.to_csv(os.path.join(outdir, "A_selected_inputs.csv"), index=False)
    print(f"\nInputs retained by MI screening (top 8) across {len(sels)} units:")
    print(sel_df.head(14).to_string(index=False))

    # GP hyper-parameters
    hrows = []
    for h in hyps:
        for nme, l in zip(h["names"], h["ls"] if len(h["ls"]) > 1 else
                          [h["ls"][0]] * len(h["names"])):
            hrows.append(dict(unit=h["unit"], model=h["model"], input=nme,
                              length_scale=l, noise_var=h["noise"],
                              const=h["const"]))
    hd = pd.DataFrame(hrows)
    hd.to_csv(os.path.join(outdir, "A_gp_hyperparameters.csv"), index=False)
    for nm in (f"GP-ARD [k=8]", f"GP-ARD [k={p}]"):
        sub = hd[hd.model == nm]
        if sub.empty:
            continue
        agg = (sub.groupby("input")["length_scale"].median().sort_values())
        print(f"\nMedian ARD length-scale per input, {nm} (short = important). "
              "Compare with the Sobol indices of Strocchi et al. (2023):")
        print(agg.head(12).round(2).to_string())
        nv = sub.groupby("unit")["noise_var"].first()
        print(f"  fitted white-noise variance (normalised-y units): "
              f"median {nv.median():.2e}, range {nv.min():.2e}..{nv.max():.2e}")
    return df


# --------------------------------------------------------------------------- PART B

def part_b(X, y, cols, inv_col, a, outdir):
    print("\n" + "=" * 78)
    print(f"PART B  conditional inverse recovery of {inv_col}")
    print("=" * 78)
    n, p = X.shape
    rng = np.random.default_rng(7)
    idx_all = rng.permutation(n)
    n_te = math.ceil(TEST_FRAC * n)
    te, tr = idx_all[:n_te], idx_all[n_te:]
    if a.quick:
        te = te[:20]
    print(f"{len(tr)} training / {len(te)} test records (all held-out cases used)")

    j = cols.index(inv_col)
    sc = StandardScaler().fit(X[tr])
    Ztr, Zte = sc.transform(X[tr]), sc.transform(X[te])
    mi = mutual_info_regression(X[tr], y[tr], random_state=0)
    keep = list(np.argsort(mi)[::-1][:8])
    if j not in keep:
        keep = keep[:-1] + [j]
    keep = np.array(keep)
    print(f"screened-8 inputs: {[cols[i] for i in keep]}")

    t0 = time.time()
    emus = {
        "Full-45 (iso GP)": (make_gp(p, False, a.restarts).fit(Ztr, y[tr]),
                             np.arange(p)),
        "Screened-8 (ARD GP)": (make_gp(8, True, a.restarts).fit(Ztr[:, keep], y[tr]),
                                keep),
    }
    print(f"emulators fitted in {(time.time() - t0) / 60:.1f} min")
    if os.environ.get("FOURCHAMBER_AUDIT_WARNINGS") == "1":
        hrows = []
        for nm, (gp, ix) in emus.items():
            h = kernel_hypers(gp)
            labels = [cols[i] for i in ix] if len(h["ls"]) > 1 else ["(isotropic)"]
            for label, ls in zip(labels, h["ls"]):
                hrows.append(dict(model=nm, input=label, length_scale=ls,
                                  const=h["const"], noise_var=h["noise"]))
        pd.DataFrame(hrows).to_csv(os.path.join(outdir, "B_gp_hyperparameters.csv"), index=False)

    y_sd = float(y.std())
    for nm, (gp, ix) in emus.items():
        _, sd_t = gp.predict(Zte[:, ix], return_std=True)
        print(f"{nm}: emulator predictive SD at the true inputs = {sd_t.mean():.2f} "
              f"({100 * sd_t.mean() / y_sd:.0f}% of the EDV SD of {y_sd:.2f})")

    truth = X[te, j]
    zdraw = np.random.default_rng(11).standard_normal(len(te))   # common random numbers
    ngrid = 400
    edge_n = 10                                                   # 2.5% of the grid
    grid_modes = {"q01-q99": (0.01, 0.99), "full range": (0.0, 1.0)}
    rows, case_rows = [], []

    for gname, (ql, qh) in grid_modes.items():
        lo, hi = np.quantile(X[:, j], [ql, qh])
        grid = np.linspace(lo, hi, ngrid)
        zgrid = (grid - sc.mean_[j]) / sc.scale_[j]
        inside = (truth >= lo) & (truth <= hi)
        mid_mae = float(np.mean(np.abs((lo + hi) / 2 - truth)))
        trmean_mae = float(np.mean(np.abs(X[tr, j].mean() - truth)))
        prior_w95 = 0.95 * (hi - lo)
        print(f"\n--- grid {gname}: [{lo:.4f}, {hi:.4f}]  prior 95% width {prior_w95:.4f}")
        print(f"    NO-OBSERVATION baselines  MAE(grid midpoint)={mid_mae:.4f}  "
              f"MAE(training mean)={trmean_mae:.4f}  "
              f"true value outside grid in {int((~inside).sum())}/{len(te)} cases")

        for ename, (gp, ix) in emus.items():
            pos = list(ix).index(j)
            MU = np.zeros((len(te), ngrid))
            SD = np.zeros((len(te), ngrid))
            for ci in range(len(te)):
                Xq = np.tile(Zte[ci, ix], (ngrid, 1))
                Xq[:, pos] = zgrid
                MU[ci], SD[ci] = gp.predict(Xq, return_std=True)

            print(f"\n  {ename}")
            print(f"  {'noise':>6}{'sigma':>8}{'MAE':>9}{'skill':>7}{'bias':>9}"
                  f"{'cov90':>8}{'cov95 [CP 95% CI]':>24}{'w95':>8}{'edge%':>7}")
            for nf in a.noise_fracs:
                sigma = nf * y_sd
                yobs = y[te] + sigma * zdraw
                var = SD ** 2 + sigma ** 2
                ll = -0.5 * ((yobs[:, None] - MU) ** 2 / var + np.log(2 * np.pi * var))
                post = np.exp(ll - ll.max(axis=1, keepdims=True))
                post /= post.sum(axis=1, keepdims=True)
                pmean = post @ grid
                mode_i = post.argmax(axis=1)
                edge = (mode_i < edge_n) | (mode_i >= ngrid - edge_n)

                c90 = np.zeros(len(te), bool)
                c95 = np.zeros(len(te), bool)
                w95 = np.zeros(len(te))
                for ci in range(len(te)):
                    order = np.argsort(post[ci])[::-1]
                    cs = np.cumsum(post[ci][order])
                    s90 = grid[order[:np.searchsorted(cs, 0.90) + 1]]
                    s95 = grid[order[:np.searchsorted(cs, 0.95) + 1]]
                    c90[ci] = s90.min() <= truth[ci] <= s90.max()
                    c95[ci] = s95.min() <= truth[ci] <= s95.max()
                    w95[ci] = s95.max() - s95.min()

                mae = float(np.mean(np.abs(pmean - truth)))
                skill = 1 - mae / mid_mae
                k95 = int(c95.sum())
                cl, ch = clopper_pearson(k95, len(te))
                print(f"  {nf:>6.2f}{sigma:>8.2f}{mae:>9.4f}{skill:>7.2f}"
                      f"{np.mean(pmean - truth):>9.4f}{c90.mean():>8.3f}"
                      f"{c95.mean():>9.3f} [{cl:.3f},{ch:.3f}]{w95.mean():>9.4f}"
                      f"{100 * edge.mean():>6.0f}%")
                rows.append(dict(
                    emulator=ename, grid=gname, noise_frac_of_EDV_SD=nf,
                    sigma_obs=sigma, n_cases=len(te), MAE=mae,
                    skill_vs_midpoint_prior=skill,
                    bias=float(np.mean(pmean - truth)),
                    RMSE=float(np.sqrt(np.mean((pmean - truth) ** 2))),
                    cov90=float(c90.mean()), cov95=float(c95.mean()),
                    cov95_CP_lo=cl, cov95_CP_hi=ch,
                    cov95_k=k95, width95=float(w95.mean()),
                    mode_on_grid_edge_frac=float(edge.mean()),
                    truth_outside_grid=int((~inside).sum()),
                    prior_midpoint_MAE=mid_mae, prior_trainmean_MAE=trmean_mae,
                    prior_width95=prior_w95))
                for ci in range(len(te)):
                    case_rows.append(dict(emulator=ename, grid=gname, noise_frac=nf,
                                          case=int(te[ci]), truth=float(truth[ci]),
                                          post_mean=float(pmean[ci]),
                                          post_mode=float(grid[mode_i[ci]]),
                                          width95=float(w95[ci]),
                                          covered95=bool(c95[ci]),
                                          mode_on_edge=bool(edge[ci])))

    pd.DataFrame(rows).to_csv(os.path.join(outdir, "B_inverse_summary.csv"), index=False)
    pd.DataFrame(case_rows).to_csv(os.path.join(outdir, "B_inverse_cases.csv"), index=False)
    print("\nskill = 1 - MAE / MAE(grid midpoint, no observation). "
          "skill near 0 means the observation adds almost nothing over the prior.")
    print("edge% = share of posteriors whose mode is in the outer 2.5% of the grid "
          "at either end (5% expected by chance for a flat posterior).")


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results_revision")
    ap.add_argument("--target", default=None)
    ap.add_argument("--invert-param", default=None)
    ap.add_argument("--k-list", type=int, nargs="+", default=[4, 8, 16, 24, 32, 45])
    ap.add_argument("--restarts", type=int, default=3,
                    help="GP optimiser restarts (0 = single start as in the manuscript)")
    ap.add_argument("--repeats", type=int, default=1,
                    help="number of 5-fold shuffles; repeat 0 uses seed 42 as in the manuscript")
    ap.add_argument("--noise-fracs", type=float, nargs="+",
                    default=[0.0, 0.02, 0.05, 0.10, 0.25, 0.50])
    ap.add_argument("--jobs", type=int, default=min(5, os.cpu_count() or 1))
    ap.add_argument("--no-tune", dest="tune", action="store_false")
    ap.add_argument("--skip-ard45", action="store_true",
                    help="skip the slow ARD GP on all 45 inputs")
    ap.add_argument("--skip-a", action="store_true")
    ap.add_argument("--skip-b", action="store_true")
    ap.add_argument("--quick", action="store_true", help="fast smoke test")
    a = ap.parse_args()

    if a.quick:
        a.restarts, a.k_list, a.tune = 0, [8, 45], False
        a.skip_ard45, a.noise_fracs = True, [0.0, 0.10, 0.50]

    quiet()
    os.makedirs(a.out, exist_ok=True)
    sys.stdout = Tee(os.path.join(a.out, "results_log.txt"))

    print(f"run started {datetime.now():%Y-%m-%d %H:%M}")
    env = (f"python {platform.python_version()} | numpy {np.__version__} | "
           f"scipy {scipy.__version__} | scikit-learn {sklearn.__version__} | "
           f"pandas {pd.__version__} | {platform.platform()} | "
           f"{os.cpu_count()} logical CPUs")
    print("software:", env)
    with open(os.path.join(a.out, "environment.txt"), "w") as f:
        f.write(env + "\n")

    P, y, target, inv = load(a.data, a.target, a.invert_param)
    X, cols = P.values.astype(float), list(P.columns)

    if not a.skip_a:
        part_a(X, y, cols, a, a.out)
    if not a.skip_b:
        part_b(X, y, cols, inv, a, a.out)

    print(f"\nAll tables are in: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
