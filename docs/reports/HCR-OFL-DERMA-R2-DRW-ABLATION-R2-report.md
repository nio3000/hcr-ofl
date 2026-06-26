# HCR-OFL-DERMA-R2-DRW-ABLATION-R2 Report

## Scope

This stage implemented DRW-aware early stopping and re-evaluated three DermaMNIST R2-DRW fair ablations. HCR-O4-L2 main protocol settings were kept fixed. Validation metrics were used for selection; test metrics were not used for selection.

## R1 Recap

R1 trained weighted-only, sampler-only, switch40, switch60, and switch70 ablations. Validation-only selection still chose the original R2-DRW encoder:

- Encoder: `dermamnist_feature_separable_resnet18_r2_drw`
- Checkpoint: `checkpoints/dermamnist_resnet18_feature_separable_encoder_r2_drw.pt`
- Best validation O4-L2 accuracy: `0.779661`
- Main protocol accuracy: `0.772070`

Several R1 ablations selected epoch 28 as the best checkpoint, before late DRW stage behavior could be fairly evaluated.

## Early Stopping Change

Updated `tools/train_feature_separable_encoder.py` with DRW-aware early stopping:

- `drw_aware`
- `no_stop_before_epoch`
- `reset_patience_at_drw_switch`
- `min_epochs_after_drw_switch`

When enabled, the effective no-stop epoch is:

```text
max(no_stop_before_epoch, switch_epoch + min_epochs_after_drw_switch)
```

The patience counter can also be reset at the DRW switch epoch.

## Fair Configs

Added:

- `configs/hcr/encoder_training/derma_r2_drw_ablation_r2/dermamnist_resnet18_r2_drw_switch60_fair.yaml`
- `configs/hcr/encoder_training/derma_r2_drw_ablation_r2/dermamnist_resnet18_r2_drw_switch70_fair.yaml`
- `configs/hcr/encoder_training/derma_r2_drw_ablation_r2/dermamnist_resnet18_r2_drw_sampler_only_fair.yaml`

All three were trained. Weighted-only fair was not added because switch60 fair already exceeded the historical validation threshold.

## Validation Summary

Output:

- `outputs/derma_r2_drw_ablation_r2_validation_summary.csv`
- `outputs/derma_r2_drw_ablation_r2_selected_config.txt`

| Config | Best epoch | Val O4-L2 acc | Val balanced acc | Val linear probe acc | Selection |
| --- | ---: | ---: | ---: | ---: | --- |
| dermamnist_resnet18_r2_drw_switch60_fair | 82 | 0.785643 | 0.625571 | 0.796610 | selected |
| dermamnist_feature_separable_resnet18_r2_drw | 91 | 0.779661 | 0.630588 | 0.787637 | not selected |
| dermamnist_resnet18_r2_drw_switch70_fair | 87 | 0.779661 | 0.629634 | 0.783649 | not selected |
| dermamnist_resnet18_r2_drw_sampler_only_fair | 89 | 0.776670 | 0.649944 | 0.784646 | not selected |

The selected fair ablation exceeded the historical R2-DRW validation threshold of `0.779661`.

## Selected Main Protocol

Because switch60 fair exceeded the historical validation threshold, a selected main protocol config was created:

- `configs/hcr/main_protocol/dermamnist_labelskew_hcr_l2_o4_feature_separable_r2_drw_ablation_r2_selected.yaml`

Executed:

```powershell
python run_hcr.py --config configs\hcr\main_protocol\dermamnist_labelskew_hcr_l2_o4_feature_separable_r2_drw_ablation_r2_selected.yaml
```

Outputs:

- `outputs/hcr_main_protocol_dermamnist_r2_drw_ablation_r2_selected_results.csv`
- `outputs/hcr_main_protocol_dermamnist_r2_drw_ablation_r2_selected_summary.csv`

Main protocol result across seeds 42, 52, and 62:

| Metric | Mean |
| --- | ---: |
| Accuracy | 0.784040 |
| Macro-F1 | 0.629709 |
| Balanced accuracy | 0.635431 |
| AUC | 0.792371 |

## Conclusion

The Derma best result is refreshed from `0.772070` to `0.784040`. This reaches the 78% line but does not reach 80%.

Recommendation: stop broad Derma optimization for now and freeze the best Derma encoder as switch60 fair unless a later stage has a targeted, single-axis hypothesis.

Legacy residue cleanup was checked for newly added configs, scripts, CSVs, and this report.
