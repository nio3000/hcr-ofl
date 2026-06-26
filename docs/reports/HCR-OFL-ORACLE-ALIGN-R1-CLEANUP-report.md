# HCR-OFL-ORACLE-ALIGN-R1-CLEANUP Report

## Part A: Oracle Boundary Alignment

Centralized O4 is diagnostic only, not part of the strict federated protocol.

| mean oracle direct | mean centralized O4 | mean federated O4 | mean HCR pre | mean HCR post |
|---:|---:|---:|---:|---:|
| 0.897911 | 0.823259 | 0.823259 | 0.823259 | 0.815135 |

| seed | direct | centralized | federated | pre | post | max logit diff |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.897911 | 0.823259 | 0.823259 | 0.823259 | 0.823259 | 0.000976562 |
| 52 | 0.897911 | 0.823259 | 0.823259 | 0.823259 | 0.798886 | 0.000976562 |
| 62 | 0.897911 | 0.823259 | 0.823259 | 0.823259 | 0.823259 | 0.000976562 |

Validation-test mismatch observed: True.
89.79% oracle direct head gap judgment: direct-head mean 0.897911 vs HCR-O4 pre mean 0.823259; if centralized/federated diffs are near zero, this gap is attributed to the O4/LDA boundary assumption rather than federated aggregation.
Alignment conclusion: refinement improves validation selection but harms test; validation-based refinement selection is unreliable and should be diagnostic-only or disabled.
Next stage recommendation: enter O4 normalization / shrinkage / logistic-head gap analysis when centralized/federated diffs are near zero and direct-head gap remains.

CSV consistency note: the refreshed main result run is `pathmnist_labelskew_hcr_oracle_upper_bound_20260622_070105` with `output_source=hcr_main_results`; this alignment run is `hcr_oracle_boundary_alignment_20260622_064930` with `output_source=hcr_oracle_boundary_alignment`. Seed52 post-refinement differs across those runs, so only pre-refinement O4/LDA and direct/centralized/federated alignment numbers should be compared across files. The `hcr_boundary_delta` field is correct inside each CSV and equals post-refinement accuracy minus pre-refinement accuracy.

## Part B: Legacy Residue Cleanup Audit

Scanned scope: entry points, src/, configs/, tools/, experiments/, outputs/, docs/, README, reports, logging/schema code.
Legacy parameter-residual aggregation is deprecated and not used as the current mainline.
HCR-OFL uses residuals only for statistical reliability estimation, not for direct parameter fusion.

Cleanup actions:
- Main result schema now writes HCR-OFL fields such as hcr_boundary_delta and hcr_validation_selection_pass.
- The active entry point is run_hcr.py.
- run_hcr.py and configs/hcr/pathmnist_labelskew_hcr_oracle_upper_bound.yaml were added as the preferred entry/config.
- New oracle alignment CSV is written to outputs/hcr_oracle_boundary_alignment.csv without legacy route fields.
- New main HCR CSV is written under outputs/hcr/pathmnist_labelskew_hcr_oracle_upper_bound_20260622_070105/results_hcr.csv with run metadata and no active legacy result headers.

| Old field | New HCR field |
|---|---|
| recovery gain | hcr_boundary_delta |
| validation gate pass | hcr_validation_selection_pass |
| finalization mode | hcr_finalization |
| selected candidate | hcr_selected_boundary |
| refinement policy | hcr_refinement_policy / hcr_refinement_type |

CSV artifact: L:/SOS_HCR-OFL/HCR-OFL/outputs/hcr_oracle_boundary_alignment.csv
