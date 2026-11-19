"""Independent audit of the digitised Sobol-to-MI comparison."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import rankdata


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = np.asarray(Image.open(HERE / "source_s12_fig1.png").convert("RGB"))
    comparison = pd.read_csv(HERE / "mi_sobol_comparison.csv")
    folds = pd.read_csv(HERE / "fold_correlations.csv")
    summary = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    mi = pd.read_csv(RESULTS / "extended_forward/mi_ranks_by_fold.csv")
    source_names = list(
        pd.read_csv(RESULTS / "_runtime/data/fourchamber/parameters.csv", nrows=1).columns
    )

    assert source.shape == (2400, 3000, 3)
    assert comparison["input"].tolist() == source_names
    assert len(comparison) == 45 and len(folds) == 15 and len(mi) == 675
    assert summary["source"]["source_image_sha256"] == digest(HERE / "source_s12_fig1.png")
    assert summary["source"]["source_pdf_sha256"] == digest(HERE / "source_s12.pdf")

    # Recover the y-axis calibration independently from black tick marks.
    black = np.all(source < 10, axis=2)
    row_counts = black[:, 210:270].sum(axis=1)
    tick_rows = np.where(row_counts >= 15)[0]
    groups = []
    for value in tick_rows:
        if not groups or value > groups[-1][-1] + 1:
            groups.append([int(value)])
        else:
            groups[-1].append(int(value))
    centres = [sum(group) / len(group) for group in groups]
    assert centres[:4] == [45.0, 91.0, 208.0, 325.0]
    slope, intercept = np.polyfit([0.4, 0.2, 0.0], centres[1:4], 1)
    pixels_per_unit = -float(slope)
    assert abs(pixels_per_unit - 585.0) < 1e-10 and abs(intercept - 325.0) < 1e-10

    resolved = ~comparison["below_raster_resolution"].astype(bool)
    assert int(resolved.sum()) == 19
    assert int((~resolved).sum()) == 26
    widths = (
        comparison.loc[resolved, "digitisation_upper"]
        - comparison.loc[resolved, "digitisation_lower"]
    )
    assert np.allclose(widths, 1.0 / pixels_per_unit)
    assert np.all(
        comparison.loc[~resolved, "digitisation_upper"]
        <= summary["digitisation"]["unresolved_upper_bound"] + 1e-15
    )

    # The ten largest bars must reproduce the order displayed in main Figure 8.
    expected_top10 = [
        "EDPshift,LV", "Rpulm", "Rsys", "EDPunload,RV", "a,v",
        "ca50,v", "bt,v", "nTRPN,a", "TRPN50,v", "TrefLvRv",
    ]
    actual_top10 = (
        comparison.sort_values(
            ["sobol_total_estimate", "source_order"], ascending=[False, True]
        )
        .head(10)["input"]
        .tolist()
    )
    assert actual_top10 == expected_top10

    mean_mi = mi.groupby("input")["mi_nats"].mean().reindex(source_names).to_numpy()
    sobol = comparison["sobol_total_estimate"].to_numpy()
    rho = float(np.corrcoef(rankdata(sobol), rankdata(mean_mi))[0, 1])
    recorded = summary["comparison"]["consensus_spearman_rho_all45_censored_tied"]
    assert abs(rho - recorded) < 1e-14

    zero_counts = mi.groupby(["rep", "fold"])["mi_nats"].apply(lambda x: int((x == 0).sum()))
    assert int(zero_counts.min()) == 20 and int(zero_counts.max()) == 27
    for (_, _), block in mi.groupby(["rep", "fold"]):
        ordered = np.sort(block["mi_nats"].to_numpy())[::-1]
        for k in (4, 8, 16):
            assert ordered[k - 1] > ordered[k]

    report = {
        "status": "PASS",
        "source_pdf_sha256": digest(HERE / "source_s12.pdf"),
        "source_image_sha256": digest(HERE / "source_s12_fig1.png"),
        "matched_parameters": 45,
        "visible_bars": int(resolved.sum()),
        "censored_bars": int((~resolved).sum()),
        "axis_tick_centres": centres[:4],
        "pixels_per_total_effect_unit": pixels_per_unit,
        "top10_matches_published_figure8_order": True,
        "independent_consensus_spearman": rho,
        "fold_rows": len(folds),
        "fold_zero_mi_range": [int(zero_counts.min()), int(zero_counts.max())],
        "top4_top8_top16_have_no_mi_boundary_ties": True,
    }
    (HERE / "audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
