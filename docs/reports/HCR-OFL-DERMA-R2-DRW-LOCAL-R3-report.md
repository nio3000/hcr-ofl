# HCR-OFL-DERMA-R2-DRW-LOCAL-R3 Report

## Scope

This stage performed a narrow local search around the current DermaMNIST best encoder, `switch60-fair`, to test whether small changes near the current DRW setting can move HCR-O4-L2 from 78.40% toward 79%-80%.

The HCR-O4-L2 main protocol was not changed. Test metrics were not used for selection.

## Current Best

- Encoder: `dermamnist_feature_separable_resnet18_r2_drw_switch60_fair`
- Checkpoint: `checkpoints/dermamnist_resnet18_feature_separable_encoder_r2_drw_switch60_fair.pt`
- Main protocol accuracy: `0.784040`
- Macro-F1: `0.629709`
- Balanced accuracy: `0.635431`
- AUC: `0.792371`
- Validation O4-L2 accuracy: `0.785643`

## Why Local Search

R2 showed that DRW-aware early stopping matters and that switch60-fair is the best current Derma encoder. This stage therefore avoided large changes such as backbone, resolution, angular losses, prototype terms, refinement, residual reliability, or weighted HCR statistics.

Only four local candidates were added:

- `configs/hcr/encoder_training/derma_r2_drw_local_r3/dermamnist_resnet18_r2_drw_switch55_fair.yaml`
- `configs/hcr/encoder_training/derma_r2_drw_local_r3/dermamnist_resnet18_r2_drw_switch65_fair.yaml`
- `configs/hcr/encoder_training/derma_r2_drw_local_r3/dermamnist_resnet18_r2_drw_switch60_fair_supcon003.yaml`
- `configs/hcr/encoder_training/derma_r2_drw_local_r3/dermamnist_resnet18_r2_drw_switch60_fair_center005.yaml`

## Training Status

All four local candidates were trained.

Outputs:

- `outputs/dermamnist_feature_separable_encoder_r2_drw_switch55_fair_summary.csv`
- `outputs/dermamnist_feature_separable_encoder_r2_drw_switch65_fair_summary.csv`
- `outputs/dermamnist_feature_separable_encoder_r2_drw_switch60_fair_supcon003_summary.csv`
- `outputs/dermamnist_feature_separable_encoder_r2_drw_switch60_fair_center005_summary.csv`

## Validation Summary

Aggregated output:

- `outputs/derma_r2_drw_local_r3_validation_summary.csv`
- `outputs/derma_r2_drw_local_r3_selected_config.txt`

| Config | Best epoch | Val O4-L2 acc | Val balanced acc | Val linear probe acc |
| --- | ---: | ---: | ---: | ---: |
| switch60-fair baseline | 82 | 0.785643 | 0.625571 | 0.796610 |
| switch55-fair | 73 | 0.784646 | 0.649922 | 0.774676 |
| switch60-fair-center005 | 73 | 0.782652 | 0.624093 | 0.768694 |
| switch60-fair-supcon003 | 78 | 0.781655 | 0.640361 | 0.782652 |
| switch65-fair | 85 | 0.781655 | 0.619941 | 0.779661 |

The tie-break rule ranks switch55-fair favorably within the 0.5 percentage point window because its validation balanced accuracy is higher. However, its primary validation O4-L2 accuracy does not exceed the switch60-fair baseline.

## Selection Decision

Selected candidate file:

- `outputs/derma_r2_drw_local_r3_selected_config.txt`

Threshold decision:

- Baseline validation O4-L2: `0.785643`
- Best new validation O4-L2: `0.784646`
- Exceeds baseline: no

Therefore no local R3 selected main protocol config was created and no local R3 main protocol was executed.

## Result

Derma best remains switch60-fair:

- Best main protocol accuracy: `0.784040`
- Reaches 79%: no
- Reaches 80%: no

Recommendation: stop Derma local optimization here and freeze switch60-fair as the current best. The local candidates did not improve the primary validation metric.

Legacy residue cleanup was checked for newly added configs, scripts, CSVs, and this report.
