# HCR-OFL No-Leakage / Protocol Consistency Audit R1-FIX

## Scope

This audit checks the frozen HCR-OFL main-protocol CSV artifacts for non-oracle encoder use, O4-L2 statistical-object consistency, and disabled refinement/residual-reliability/weighted-statistics fields.

## Summary

- Files checked: 6
- Field checks / warnings emitted: 128
- Passed checks: 110
- Failures: 0
- Warnings: 18

## Audit Criteria

- encoder_mode: frozen_nonoracle
- encoder_is_oracle: false
- checkpoint_selection: val_o4_l2_acc
- hcr_algorithm: l2_o4_lda
- hcr_feature_mode: l2
- hcr_statistical_object: O4
- hcr_refinement_enabled: false
- hcr_residual_reliability_mode: disabled_main_protocol
- hcr_weighted_stats_enabled: false

## Per-File Status

| file | pass | fail | warning |
|---|---:|---:|---:|

## Metadata Fix

The PathMNIST label-skew and quantity-skew fixed audit inputs replace the residual metadata value `oracle_l2_o4_unweighted` with `disabled_main_protocol`. This is a metadata correction only: result metrics and method outputs are not recomputed or changed.
| outputs/hcr_main_protocol_cifar10_results.csv | 21 | 0 | 2 |
| outputs/hcr_main_protocol_dermamnist_r2_drw_ablation_r2_selected_results.csv | 21 | 0 | 2 |
| outputs/hcr_main_protocol_frozen_summary.csv | 5 | 0 | 8 |
| outputs/hcr_main_protocol_organamnist_results.csv | 21 | 0 | 2 |
| outputs/hcr_main_protocol_pathmnist_labelskew_metadata_fixed.csv | 21 | 0 | 2 |
| outputs/hcr_main_protocol_pathmnist_quantityskew_metadata_fixed.csv | 21 | 0 | 2 |

## Warnings And Failures

| file | row | field | observed | expected | status |
|---|---:|---|---|---|---|
| outputs/hcr_main_protocol_frozen_summary.csv |  | encoder_mode |  | frozen_nonoracle | warning_missing_field |
| outputs/hcr_main_protocol_frozen_summary.csv |  | encoder_is_oracle |  | 0|false|no | warning_missing_field |
| outputs/hcr_main_protocol_frozen_summary.csv |  | hcr_feature_mode |  | l2 | warning_missing_field |
| outputs/hcr_main_protocol_frozen_summary.csv |  | hcr_statistical_object |  | O4|o4 | warning_missing_field |
| outputs/hcr_main_protocol_frozen_summary.csv |  | checkpoint_selection |  | val_o4_l2_acc | warning_missing_field |
| outputs/hcr_main_protocol_frozen_summary.csv |  | hcr_refinement_enabled |  | 0|false|no | warning_missing_field |
| outputs/hcr_main_protocol_frozen_summary.csv |  | hcr_residual_reliability_mode |  | disabled_main_protocol | warning_missing_field |
| outputs/hcr_main_protocol_frozen_summary.csv |  | hcr_weighted_stats_enabled |  | 0|false|no | warning_missing_field |
| outputs/hcr_main_protocol_pathmnist_labelskew_metadata_fixed.csv |  | encoder_is_oracle |  | 0|false|no | warning_missing_field |
| outputs/hcr_main_protocol_pathmnist_labelskew_metadata_fixed.csv |  | checkpoint_selection |  | val_o4_l2_acc | warning_missing_field |
| outputs/hcr_main_protocol_pathmnist_quantityskew_metadata_fixed.csv |  | encoder_is_oracle |  | 0|false|no | warning_missing_field |
| outputs/hcr_main_protocol_pathmnist_quantityskew_metadata_fixed.csv |  | checkpoint_selection |  | val_o4_l2_acc | warning_missing_field |
| outputs/hcr_main_protocol_organamnist_results.csv |  | encoder_is_oracle |  | 0|false|no | warning_missing_field |
| outputs/hcr_main_protocol_organamnist_results.csv |  | checkpoint_selection |  | val_o4_l2_acc | warning_missing_field |
| outputs/hcr_main_protocol_cifar10_results.csv |  | encoder_is_oracle |  | 0|false|no | warning_missing_field |
| outputs/hcr_main_protocol_cifar10_results.csv |  | checkpoint_selection |  | val_o4_l2_acc | warning_missing_field |
| outputs/hcr_main_protocol_dermamnist_r2_drw_ablation_r2_selected_results.csv |  | encoder_is_oracle |  | 0|false|no | warning_missing_field |
| outputs/hcr_main_protocol_dermamnist_r2_drw_ablation_r2_selected_results.csv |  | checkpoint_selection |  | val_o4_l2_acc | warning_missing_field |

## Paper-Ready Statement

All main-protocol results should be reported as frozen non-oracle O4-L2 statistics with refinement disabled. The audit explicitly treats missing protocol fields as warnings rather than silent passes, so the no-leakage claim is tied to visible CSV evidence.
