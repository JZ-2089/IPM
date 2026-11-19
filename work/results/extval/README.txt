CORRECTED EXTENSION VALIDATION - FILE INDEX

Start with VALIDATION_REPORT_ZH.txt or VALIDATION_REPORT_EN.txt; summary.json is machine-readable.
No v5 manuscript edits are included. All generated outputs remain under work/results/extval/.

Key tables:
forward_20_outputs.csv:20-output15fold GP summary.
joint_at_5pct.csv: six inverse strategies,5% noise,64 draws per82cases.
joint_primary_all_conditions.csv: all primary-prior noise/strategy summaries.
paired_case_bootstrap_joint.csv: paired82-case bootstrap after within-case draw averaging.
propagation_19_outputs.csv:19 unobserved-output means; conditioning EDV is excluded.
domain_stress.csv: two325/82 cohorts; common259-training-row normalization.

Full records and fitted hyperparameters:
gp/oof_predictions.csv, gp/cv_hyperparameters.csv, gp/cv_warnings.csv.
gp/propagation_case_draw_output.csv.gz and propagation_case_draw_inverse.csv.gz.
gp/propagation_output_summary.csv and propagation_output_zero_noise_case_bootstrap.csv.
joint/evaluation_training_range_*/case_draw_results.csv and condition_summary.csv.
joint/evaluation_training_percentile_1_99_*/ contains prior sensitivity, all82 cases retained.
joint/gp_fits.csv, nested_oof_residuals.csv, residual_correlation.csv, warnings.csv.
domain/ contains per-fold support diagnostics, all20output stress metrics and readable figures.

Checks:independent_validation.json, canonical_evidence_validation.json,
optimization_sensitivity.json, protection_verification.json and component verification files.
PROTOCOL.txt records the common protocol; environment_full.json records exact local versions.
Full command/exits are retained in ROOT_TOOL_COMMANDS.json and component command ledgers.

Re-run INSIDE this existing project (the validation folder is an overlay, not an installer):
Set-ExecutionPolicy -Scope Process Bypass
.\work\results\extval\run_corrected.ps1 -Mode check
.\work\results\extval\run_corrected.ps1 -Mode paper -Jobs 2
.\work\results\extval\run_corrected.ps1 -Mode verify
Use the recorded project Python environment. Scripts reject stale cache provenance.
The main paper runner includes all corrected branches; it never calls old manuscript writers.
