"""Digitise published LV-EDV total effects and compare them with fold-wise MI.

The source vector is extracted from Figure 1, first panel, of Strocchi et al.
(2023) Supplementary File S12.  PLOS distributes that panel as a raster image,
so the output records a one-pixel interval for visible bars and a conservative
upper limit for bars hidden by the zero-axis stroke.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import rankdata, spearmanr


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
SOURCE_PDF = HERE / "source_s12.pdf"
SOURCE_IMAGE = HERE / "source_s12_fig1.png"
PARAMETERS = RESULTS / "_runtime/data/fourchamber/parameters.csv"
MI_FILE = RESULTS / "extended_forward/mi_ranks_by_fold.csv"

SOURCE_URL = (
    "https://journals.plos.org/ploscompbiol/article/file?"
    "id=10.1371/journal.pcbi.1011257.s012&type=supplementary"
)
ARTICLE_DOI = "10.1371/journal.pcbi.1011257"

# Coordinates in the 3000 x 2400 image embedded in S12, Figure 1.
# Tick centres were independently identified at y = 91 (0.4), 208 (0.2)
# and 325 (0.0), giving 585 pixels per unit total-order effect.
BASELINE_Y = 325.0
PIXELS_PER_UNIT = 585.0
FIRST_BAR_CENTRE_X = 387.5
BAR_SPACING_X = 55.1
BAR_HALF_WINDOW = 24
PANEL_TOP = 40
PANEL_BOTTOM = 323
HIDDEN_BAR_UPPER = 3.0 / PIXELS_PER_UNIT


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def top_set(values: np.ndarray, k: int) -> set[int]:
    return set(np.argsort(-values, kind="stable")[:k].tolist())


def jaccard(left: set[int], right: set[int]) -> float:
    return len(left & right) / len(left | right)


def digitise(parameter_names: list[str]) -> pd.DataFrame:
    image = np.asarray(Image.open(SOURCE_IMAGE).convert("RGB"))
    if image.shape != (2400, 3000, 3):
        raise ValueError(f"Unexpected S12 image shape: {image.shape}")

    # Orange fill, including antialiased darker edge pixels.
    orange = (
        (image[:, :, 0] > 180)
        & (image[:, :, 1] > 70)
        & (image[:, :, 1] < 180)
        & (image[:, :, 2] < 40)
    )
    records = []
    for index, name in enumerate(parameter_names):
        centre = FIRST_BAR_CENTRE_X + BAR_SPACING_X * index
        x0 = int(round(centre - BAR_HALF_WINDOW))
        x1 = int(round(centre + BAR_HALF_WINDOW))
        yy, _ = np.where(orange[PANEL_TOP:PANEL_BOTTOM, x0:x1])
        if len(yy):
            first_orange_row = int(yy.min() + PANEL_TOP)
            # The true horizontal boundary lies within the one-pixel interval
            # immediately above the first filled raster row.
            lower = (BASELINE_Y - first_orange_row) / PIXELS_PER_UNIT
            upper = (BASELINE_Y - first_orange_row + 1.0) / PIXELS_PER_UNIT
            estimate = (lower + upper) / 2.0
            censored = False
        else:
            first_orange_row = None
            lower, upper = 0.0, HIDDEN_BAR_UPPER
            estimate = 0.0
            censored = True
        records.append(
            {
                "input": name,
                "source_order": index + 1,
                "first_orange_row": first_orange_row,
                "sobol_total_estimate": estimate,
                "digitisation_lower": lower,
                "digitisation_upper": upper,
                "digitisation_half_step": (upper - lower) / 2.0,
                "below_raster_resolution": censored,
            }
        )
    frame = pd.DataFrame(records)
    frame["sobol_rank_tie_averaged"] = rankdata(
        -frame["sobol_total_estimate"].to_numpy(), method="average"
    )
    return frame


def compare(sobol: pd.DataFrame, mi: pd.DataFrame):
    if len(mi) != 45 * 15:
        raise ValueError(f"Expected 675 MI rows, found {len(mi)}")
    if set(mi["input"]) != set(sobol["input"]):
        raise ValueError("MI and source parameter labels are not a one-to-one match")

    order = sobol["input"].tolist()
    mi["input"] = pd.Categorical(mi["input"], categories=order, ordered=True)
    consensus = (
        mi.groupby("input", observed=False)
        .agg(
            mean_mi_nats=("mi_nats", "mean"),
            median_mi_nats=("mi_nats", "median"),
            mean_saved_rank=("rank", "mean"),
            top8_selections=("rank", lambda x: int((x <= 8).sum())),
            zero_mi_folds=("mi_nats", lambda x: int((x == 0).sum())),
        )
        .reset_index()
    )
    consensus["input"] = consensus["input"].astype(str)
    consensus["mean_mi_rank_tie_averaged"] = rankdata(
        -consensus["mean_mi_nats"].to_numpy(), method="average"
    )
    comparison = sobol.merge(consensus, on="input", validate="one_to_one")

    sobol_values = comparison["sobol_total_estimate"].to_numpy()
    mean_mi = comparison["mean_mi_nats"].to_numpy()
    consensus_rho = float(spearmanr(sobol_values, mean_mi).statistic)
    resolved = ~comparison["below_raster_resolution"].to_numpy()
    resolved_rho = float(spearmanr(sobol_values[resolved], mean_mi[resolved]).statistic)

    fold_rows = []
    source_sets = {k: top_set(sobol_values, k) for k in (4, 8, 16)}
    for (rep, fold), block in mi.groupby(["rep", "fold"]):
        block = block.set_index("input").loc[order]
        fold_mi = block["mi_nats"].to_numpy(dtype=float)
        row = {
            "rep": int(rep),
            "repeat_seed": 42 + int(rep),
            "fold": int(fold),
            "fold_display": int(fold) + 1,
            "spearman_rho_all45": float(spearmanr(sobol_values, fold_mi).statistic),
            "spearman_rho_resolved": float(
                spearmanr(sobol_values[resolved], fold_mi[resolved]).statistic
            ),
            "zero_mi_parameters": int((fold_mi == 0).sum()),
        }
        for k in (4, 8, 16):
            mi_set = top_set(fold_mi, k)
            overlap = len(source_sets[k] & mi_set)
            row[f"top{k}_overlap"] = overlap
            row[f"top{k}_jaccard"] = jaccard(source_sets[k], mi_set)
        fold_rows.append(row)
    folds = pd.DataFrame(fold_rows).sort_values(["rep", "fold"])

    consensus_sets = {k: top_set(mean_mi, k) for k in (4, 8, 16)}
    overlap_summary = {}
    for k in (4, 8, 16):
        overlap = len(source_sets[k] & consensus_sets[k])
        overlap_summary[str(k)] = {
            "consensus_overlap": overlap,
            "consensus_jaccard": jaccard(source_sets[k], consensus_sets[k]),
            "random_set_expected_overlap": k * k / 45.0,
            "fold_overlap_mean": float(folds[f"top{k}_overlap"].mean()),
            "fold_overlap_min": int(folds[f"top{k}_overlap"].min()),
            "fold_overlap_max": int(folds[f"top{k}_overlap"].max()),
        }

    repeat_means = (
        folds.groupby("repeat_seed")[
            ["spearman_rho_all45", "spearman_rho_resolved", "top8_overlap"]
        ]
        .mean()
        .reset_index()
        .to_dict(orient="records")
    )
    selected8_mass = float(sobol_values[list(consensus_sets[8])].sum())
    total_digitised_mass = float(sobol_values.sum())
    summary = {
        "status": "PASS",
        "source": {
            "article_doi": ARTICLE_DOI,
            "supplement": "S12 Figure 1, first panel (LV EDV total effects)",
            "url": SOURCE_URL,
            "source_pdf_sha256": sha256(SOURCE_PDF),
            "source_image_sha256": sha256(SOURCE_IMAGE),
            "source_image_shape": [2400, 3000, 3],
            "index_type": "total-order Sobol effect",
            "output": "EDV,lv",
        },
        "digitisation": {
            "matched_parameters": 45,
            "resolved_bars": int(resolved.sum()),
            "below_raster_resolution": int((~resolved).sum()),
            "visible_bar_half_step": 0.5 / PIXELS_PER_UNIT,
            "unresolved_upper_bound": HIDDEN_BAR_UPPER,
            "axis_baseline_y": BASELINE_Y,
            "axis_pixels_per_unit": PIXELS_PER_UNIT,
        },
        "comparison": {
            "consensus_spearman_rho_all45_censored_tied": consensus_rho,
            "consensus_spearman_rho_resolved": resolved_rho,
            "fold_rho_all45_mean": float(folds["spearman_rho_all45"].mean()),
            "fold_rho_all45_sd": float(folds["spearman_rho_all45"].std(ddof=1)),
            "fold_rho_all45_median": float(folds["spearman_rho_all45"].median()),
            "fold_rho_all45_min": float(folds["spearman_rho_all45"].min()),
            "fold_rho_all45_max": float(folds["spearman_rho_all45"].max()),
            "fold_rho_resolved_mean": float(folds["spearman_rho_resolved"].mean()),
            "fold_rho_resolved_sd": float(folds["spearman_rho_resolved"].std(ddof=1)),
            "repeat_means": repeat_means,
            "topk_overlap": overlap_summary,
            "digitised_total_index_mass": total_digitised_mass,
            "consensus_mi_top8_digitised_mass": selected8_mass,
            "consensus_mi_top8_fraction_of_digitised_mass": selected8_mass
            / total_digitised_mass,
        },
        "interpretation": (
            "Descriptive concordance within the shared simulation design. MI is marginal; "
            "total-order effects include interactions. The all-45 coefficient treats bars "
            "below the S12 raster resolution as a tied zero group."
        ),
    }
    return comparison, folds, summary


def plot_comparison(comparison: pd.DataFrame, summary: dict):
    resolved = comparison[~comparison["below_raster_resolution"]].copy()
    resolved = resolved.sort_values("sobol_total_estimate", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), dpi=180)

    ax = axes[0]
    ax.scatter(
        comparison["sobol_total_estimate"],
        comparison["mean_mi_nats"],
        s=20,
        color="#17365D",
        alpha=0.8,
    )
    for _, row in resolved.head(8).iterrows():
        ax.annotate(
            row["input"],
            (row["sobol_total_estimate"], row["mean_mi_nats"]),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=6.5,
        )
    ax.set_xlabel("Published total-order effect (digitised)")
    ax.set_ylabel("Mean training-fold MI (nats)")
    ax.set_title(
        "a  All 45 inputs\n"
        f"tie-aware Spearman ρ = {summary['comparison']['consensus_spearman_rho_all45_censored_tied']:.3f}"
    )
    ax.grid(alpha=0.2)

    ax = axes[1]
    y = np.arange(len(resolved))
    ax.barh(y, resolved["sobol_total_estimate"], color="#4F81BD", alpha=0.9)
    ax.set_yticks(y, resolved["input"], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel("Digitised total-order effect")
    ax.set_title(f"b  {len(resolved)} effects above raster resolution")
    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()
    fig.savefig(HERE / "sobol_mi_comparison.png", dpi=300, bbox_inches="tight")
    fig.savefig(HERE / "sobol_mi_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def report(comparison: pd.DataFrame, folds: pd.DataFrame, summary: dict):
    comp = summary["comparison"]
    top8 = comp["topk_overlap"]["8"]
    important = comparison.sort_values("sobol_total_estimate", ascending=False).head(10)
    rows = "\n".join(
        f"| `{row.input}` | {row.sobol_total_estimate:.4f} | "
        f"{row.mean_mi_rank_tie_averaged:.1f} | {int(row.top8_selections)}/15 |"
        for row in important.itertuples()
    )
    text = f"""# Numerical comparison of published LV-EDV Sobol effects and mutual information

## Source and extraction

The source is Strocchi et al. (2023), Supplementary File S12, Figure 1, first
panel, for the whole-organ LV end-diastolic volume output `EDV,lv`.  The panel
reports total-order Sobol effects averaged over 1,000 samples of the source GP
posterior.  PLOS supplies the plotted values as a 3,000 x 2,400 raster, not as a
numeric table.  We therefore digitised the 45 bars using the released parameter
order.  {summary['digitisation']['resolved_bars']} bars were above the raster
resolution; the remaining {summary['digitisation']['below_raster_resolution']} were
treated as a tied, left-censored group below {summary['digitisation']['unresolved_upper_bound']:.4f}.
Visible values have a one-pixel half-step of
{summary['digitisation']['visible_bar_half_step']:.4f}.

## Concordance

Across all 45 inputs, the tie-aware Spearman correlation between digitised
total-order effects and mean training-fold MI was
**{comp['consensus_spearman_rho_all45_censored_tied']:.3f}**.  Across the 15
outer folds it averaged **{comp['fold_rho_all45_mean']:.3f} +/-
{comp['fold_rho_all45_sd']:.3f}**, with range
**{comp['fold_rho_all45_min']:.3f} to {comp['fold_rho_all45_max']:.3f}**.  When
restricted to the {summary['digitisation']['resolved_bars']} source effects that
were resolvable in the published raster, consensus correlation was
**{comp['consensus_spearman_rho_resolved']:.3f}**.
These are descriptive partition-variation summaries, not independent-fold
confidence intervals.

The consensus source and MI top-eight sets shared **{top8['consensus_overlap']}
of 8** parameters (Jaccard {top8['consensus_jaccard']:.3f}); fold-specific
overlap averaged {top8['fold_overlap_mean']:.2f} and ranged from
{top8['fold_overlap_min']} to {top8['fold_overlap_max']}.  A pair of independent
eight-element sets drawn from 45 inputs would overlap by {top8['random_set_expected_overlap']:.2f}
parameters on average.  The consensus MI top-eight captured
{100 * comp['consensus_mi_top8_fraction_of_digitised_mass']:.1f}% of the summed
digitised total-order index mass.  This is not a percentage of output variance,
because total-order effects include interactions and need not sum to one.

## Ten largest published effects

| Input | Digitised total effect | Mean-MI rank | MI top eight |
|---|---:|---:|---:|
{rows}

## Interpretation

The comparison shows concordance for the dominant loading and unloading
parameters, but weaker agreement for several passive or cellular effects.
This difference is expected because MI measures marginal dependence in each
training partition, whereas total-order Sobol effects include all interactions
under the source study's screened input design.  Twenty to 27 MI estimates per
fold were exactly zero, so all correlations were recomputed from numeric MI
values with average ranks for ties; the saved feature-selection ranks were not
used for correlation.
"""
    (HERE / "SOBOL_MI_COMPARISON_REPORT.md").write_text(text, encoding="utf-8")


def main():
    parameter_names = list(pd.read_csv(PARAMETERS, nrows=1).columns)
    if len(parameter_names) != 45:
        raise ValueError("Expected 45 released Four-Chamber parameters")
    mi = pd.read_csv(MI_FILE)
    sobol = digitise(parameter_names)
    comparison, folds, summary = compare(sobol, mi)

    sobol.to_csv(HERE / "published_sobol_digitised.csv", index=False)
    comparison.to_csv(HERE / "mi_sobol_comparison.csv", index=False)
    folds.to_csv(HERE / "fold_correlations.csv", index=False)
    (HERE / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    plot_comparison(comparison, summary)
    report(comparison, folds, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
