# HCR-OFL Result Schema

Main result CSV files use HCR-OFL field semantics. Legacy fields are not written to the active result schema.

| Field | Meaning |
| --- | --- |
| dataset | Dataset name from the config. |
| split_type | Federated split type, such as label skew or quantity skew. |
| alpha | Split concentration or stress parameter when available. |
| seed | Random seed for this run. |
| method | Always `HCR-OFL` for the current mainline. |
| hcr_pre_refinement_acc | Test accuracy before virtual/calibration refinement. |
| hcr_post_refinement_acc | Test accuracy after selected refinement. |
| hcr_pre_refinement_macro_f1 | Test macro F1 before refinement. |
| hcr_post_refinement_macro_f1 | Test macro F1 after selected refinement. |
| hcr_pre_refinement_balanced_acc | Test balanced accuracy before refinement. |
| hcr_post_refinement_balanced_acc | Test balanced accuracy after selected refinement. |
| hcr_pre_refinement_auc | Test AUC before refinement. |
| hcr_post_refinement_auc | Test AUC after selected refinement. |
| hcr_boundary_delta | Post-refinement accuracy minus pre-refinement accuracy. |
| hcr_validation_selection_pass | Validation-based selection result. This does not guarantee test-set safety. |
| hcr_refinement_type | Selected boundary/refinement stage. |
| hcr_finalization | Final HCR boundary finalization label. |
| hcr_residual_reliability_enabled | Whether residual-derived statistical reliability was active. |
| hcr_residual_reliability_mode | Reliability-estimation mode. |
| hcr_weighted_stats_enabled | Whether client statistical objects were weighted. |
| hcr_effective_total_count | Effective weighted statistical support. |
| hcr_effective_class_support_min | Minimum effective class support. |
| hcr_cov_condition_number | Condition number of the reconstructed covariance object. |

Deprecated mapping:

| Legacy field | HCR-OFL field |
| --- | --- |
| recovery gain | hcr_boundary_delta |
| validation gate pass | hcr_validation_selection_pass |
| finalization mode | hcr_finalization |
| selected candidate | hcr_selected_boundary |
| refinement policy | hcr_refinement_type / hcr_refinement_policy |
