# HCR-OFL-EVIDENCE-CHAIN-REVIEWER-GUARD-R1-FIX Report

## R1 Blocker Recap

R1 had two blockers:

1. The no-leakage audit still had six failures caused by stale PathMNIST residual-mode metadata.
2. Partial participation stress rows for participation rates below 1.0 were marked `not_run`.

Both blockers are fixed in this stage.

## Metadata-Only Correction

Generated metadata-fixed PathMNIST CSVs:

- `outputs/hcr_main_protocol_pathmnist_labelskew_metadata_fixed.csv`
- `outputs/hcr_main_protocol_pathmnist_quantityskew_metadata_fixed.csv`

Raw CSV backups:

- `outputs/hcr_main_protocol_pathmnist_labelskew.csv.raw_backup`
- `outputs/hcr_main_protocol_pathmnist_quantityskew.csv.raw_backup`

This is a metadata-only correction. Numerical results are unchanged. The stale residual-mode label is replaced by `disabled_main_protocol` to match the actual main-protocol setting where residual reliability is disabled.

Also generated:

- `outputs/hcr_main_protocol_frozen_summary_fixed.csv`

The fixed frozen summary only updates PathMNIST result-source pointers to the metadata-fixed CSVs.

## No-Leakage Audit Fixed

Command:

```powershell
python tools\hcr_no_leakage_protocol_audit.py --fixed
```

Outputs:

- `outputs/hcr_no_leakage_protocol_audit_fixed.csv`
- `docs/reports/HCR-OFL-NO-LEAKAGE-PROTOCOL-AUDIT-R1-FIX-report.md`

Result:

- failures: `0`
- blocking mismatches: `0`
- warnings: `18`

The warnings are missing optional metadata or compact frozen-summary fields. They are not blocking protocol mismatches.

## Partial Participation Stress Test

Command:

```powershell
python tools\run_hcr_partial_participation_stress.py --real
```

Outputs:

- `outputs/hcr_partial_participation_pathmnist_results.csv`
- `outputs/hcr_partial_participation_dermamnist_results.csv`
- `outputs/hcr_partial_participation_summary.csv`
- `tables/hcr_partial_participation_stress_table.md`
- `tables/hcr_partial_participation_stress_table.tex`

Summary:

| Dataset | Rate | Completed | Not run | Balanced acc mean | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| DermaMNIST | 0.25 | 9 | 0 | 0.619866 | completed |
| DermaMNIST | 0.50 | 9 | 0 | 0.634281 | completed |
| DermaMNIST | 0.75 | 9 | 0 | 0.634648 | completed |
| DermaMNIST | 1.00 | 9 | 0 | 0.635431 | completed |
| PathMNIST | 0.25 | 9 | 0 | 0.857972 | completed |
| PathMNIST | 0.50 | 9 | 0 | 0.870440 | completed |
| PathMNIST | 0.75 | 9 | 0 | 0.870492 | completed |
| PathMNIST | 1.00 | 9 | 0 | 0.870159 | completed |

All participation rates below 1.0 are real runs. No row remains `not_run`.

Implementation notes:

- PathMNIST uses the current frozen non-oracle PathMNIST main-protocol config.
- DermaMNIST uses the adopted R2-DRW switch60-fair config.
- Empty clients are skipped when computing uploaded statistics, matching the main protocol behavior.
- Only sampled participating client statistics are aggregated for rates below 1.0.

## Encoder Sanity Table Fixed

Regenerated:

- `outputs/hcr_encoder_sanity_frozen.csv`
- `tables/hcr_encoder_sanity_frozen_table.md`
- `tables/hcr_encoder_sanity_frozen_table.tex`

Fix:

- `main_protocol_acc` now reads frozen main accuracy.
- `main_protocol_balanced_acc` is a separate field.
- DermaMNIST uses `dermamnist_feature_separable_resnet18_r2_drw_switch60_fair`.

## Baseline Wording Cleanup

Cleaned wording in:

- `outputs/hcr_baseline_comparison_frozen.csv`
- `tables/hcr_baseline_comparison_frozen_table.tex`
- `tables/hcr_paper_table_index.md`
- `docs/reports/HCR-OFL-BASELINE-COMPARISON-FREEZE-R1-FIX-report.md`

Forbidden wording was replaced with:

- `Internal diagnostic baselines are not current HCR-OFL encoder-optimized main-protocol results.`
- `Internal diagnostic comparison under a separate statistical-object protocol.`

## Reviewer-Risk Matrix

| Risk | Fixed evidence | Status |
| --- | --- | --- |
| Test leakage / oracle leakage | fixed audit outputs with zero failures | fixed |
| Stale PathMNIST residual metadata | metadata-fixed CSVs with unchanged metrics | fixed |
| Zero-variance objection | real partial-participation stress test completed | fixed |
| Encoder sanity ambiguity | explicit accuracy vs balanced-accuracy fields | fixed |
| Baseline wording ambiguity | internal diagnostic wording cleanup | fixed |
| Derma over-tuning concern | switch60-fair adopted; local-r3 excluded by validation primary | fixed |

## Blocking Issue Status

Blocking issue: none.

The project may proceed to `HCR-OFL-PAPER-RESULTS-WRITING-R1`.
