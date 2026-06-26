# HCR-OFL-DERMA-R2-DRW-ABLATION-R1 Report

## Scope

This stage performed a small validation-driven DermaMNIST R2-DRW ablation around the current best HCR encoder. The fixed HCR main protocol was kept unchanged. Test metrics were not used for encoder selection.

## Ablation Configs

Created encoder configs:

- `configs/hcr/encoder_training/derma_r2_drw_ablation/dermamnist_resnet18_r2_drw_switch40.yaml`
- `configs/hcr/encoder_training/derma_r2_drw_ablation/dermamnist_resnet18_r2_drw_switch60.yaml`
- `configs/hcr/encoder_training/derma_r2_drw_ablation/dermamnist_resnet18_r2_drw_switch70.yaml`
- `configs/hcr/encoder_training/derma_r2_drw_ablation/dermamnist_resnet18_r2_drw_weighted_only.yaml`
- `configs/hcr/encoder_training/derma_r2_drw_ablation/dermamnist_resnet18_r2_drw_sampler_only.yaml`
- `configs/hcr/encoder_training/derma_r2_drw_ablation/dermamnist_resnet18_r2_drw_logit_adjust.yaml`

The logit-adjust config is a design-only placeholder because logit adjustment is not implemented in the encoder trainer.

## Validation Selection

Summary script:

- `tools/hcr_derma_drw_ablation_summary.py`

Outputs:

- `outputs/derma_r2_drw_ablation_validation_summary.csv`
- `outputs/derma_r2_drw_ablation_selected_config.txt`

Selection rule:

- Primary: highest `best_val_o4_l2_acc`.
- Tie window: `0.005`.
- Tie-break: higher `best_val_balanced_acc`, then higher `best_val_linear_probe_acc`.

Validation result:

| Config | Best epoch | Val O4-L2 acc | Val balanced acc | Val linear probe acc | Selection |
| --- | ---: | ---: | ---: | ---: | --- |
| dermamnist_feature_separable_resnet18_r2_drw | 91 | 0.779661 | 0.630588 | 0.787637 | selected |
| dermamnist_resnet18_r2_drw_sampler_only | 28 | 0.768694 | 0.632568 | 0.769691 | not selected |
| dermamnist_resnet18_r2_drw_switch40 | 28 | 0.768694 | 0.632568 | 0.769691 | not selected |
| dermamnist_resnet18_r2_drw_switch60 | 28 | 0.768694 | 0.632568 | 0.769691 | not selected |
| dermamnist_resnet18_r2_drw_switch70 | 28 | 0.768694 | 0.632568 | 0.769691 | not selected |
| dermamnist_resnet18_r2_drw_weighted_only | 28 | 0.768694 | 0.632568 | 0.769691 | not selected |

Selected encoder:

- Config: `configs/hcr/encoder_training/dermamnist_feature_separable_resnet18_r2_drw.yaml`
- Checkpoint: `checkpoints/dermamnist_resnet18_feature_separable_encoder_r2_drw.pt`

## Selected Main Protocol

Created selected main protocol config:

- `configs/hcr/main_protocol/dermamnist_labelskew_hcr_l2_o4_feature_separable_r2_drw_selected.yaml`

Executed command:

```powershell
python run_hcr.py --config configs\hcr\main_protocol\dermamnist_labelskew_hcr_l2_o4_feature_separable_r2_drw_selected.yaml
```

Outputs:

- `outputs/hcr_main_protocol_dermamnist_r2_drw_selected_results.csv`
- `outputs/hcr_main_protocol_dermamnist_r2_drw_selected_summary.csv`

Selected main protocol result across seeds 42, 52, and 62:

| Metric | Mean |
| --- | ---: |
| Accuracy | 0.772070 |
| Macro-F1 | 0.604888 |
| Balanced accuracy | 0.639994 |
| AUC | 0.796691 |

## Conclusion

The validation-selected encoder remains the original R2-DRW encoder. The five trained ablations did not improve the validation primary metric. The selected main protocol reproduces the current DermaMNIST HCR result of 77.21% accuracy and does not reach 78%, 80%, or 85%.

No refinement or weighted HCR statistics were enabled. The fixed HCR main protocol was preserved.
