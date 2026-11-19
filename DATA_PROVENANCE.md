# Data provenance and permitted scope

## Released Four-Chamber simulation data

Source: Strocchi et al. (2022), *Cell to Whole Organ Global Sensitivity Analysis on a Four-chamber Heart Electromechanics Model Using Gaussian Processes Emulators - Training Datasets*, Zenodo v1, DOI [10.5281/zenodo.7405335](https://doi.org/10.5281/zenodo.7405335). The associated study is Strocchi et al. (2023), *PLOS Computational Biology* 19(6):e1011257, DOI [10.1371/journal.pcbi.1011257](https://doi.org/10.1371/journal.pcbi.1011257).

The primary Zenodo API metadata was checked on 19 November 2026 and declares `cc-by-4.0`, open access. Its machine-readable snapshot is `data/zenodo_7405335_metadata.json`. The original archive `data/fourchamber.tar.xz` is unmodified:

- Bytes: 80,364.
- MD5: `665a1dc951ca21c3f0415f3e7893f955` (also recorded upstream).
- SHA-256: `d6c710dbdfdb7ddcd4ea86775fd024bfe3287f0d39262cf12ea77086e553a87d`.
- License: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

The extracted `data/fourchamber/parameters.csv` and `outputs.csv` are byte-identical to their archive members. There are 407 ordered rows, 45 input columns and 20 output columns. Alignment uses the paired released row order; no separate simulation identifier is asserted. The source anatomy is fixed. These are simulated scalar biomarkers, not patient records or spatial displacement/stress/strain fields.

## Derived records

The complete release snapshot combines the validated baseline v4 reproducibility bundle and the corrected extension-validation overlay. Their source hashes are retained in `records/source_archive_hashes.json`. The four joint case/draw CSVs were compressed with gzip without changing their decompressed bytes. Gzip and expanded SHA-256 hashes are recorded in `records/compressed_members.json`.

Published copies of metadata/command logs replace local usernames, interpreter locations and absolute project paths with portable placeholders. Scientific values are preserved. Two GP scripts use the canonical prepared source-data directory in place of a historical imported-data default; this is a path-only change. Original source hashes and the mapping to deposited files are retained.

The first joint run did not capture a launch-time source digest; the later explicitly documented provenance adoption is retained and is not described as a pre-launch record. Check the component provenance records for that distinction. The independent observation draws do not increase the number of distinct inverse holdouts beyond 82.

## Synthetic fields and source figures

The annulus data are generated analytically by the included code and do not come from the Four-Chamber dataset. The released source paper's Sobol raster and supplementary PDF are retained only to document the numerical digitisation comparison. They remain attributed to Strocchi et al. (2023) under the source article's Creative Commons Attribution terms. No source-paper funding statement is transferred to the current manuscript.
