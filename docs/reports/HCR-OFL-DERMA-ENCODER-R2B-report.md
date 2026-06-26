# HCR-OFL-DERMA-ENCODER-R2B Report

## Stage Goal

This stage backs away from the aggressive Derma R3 direction and performs conservative tuning around the best Derma R2 encoder recipe.

R2B keeps the fixed HCR-O4-L2 main protocol unchanged:

- Method: `HCR-OFL`
- Algorithm: `l2_o4_lda`
- Feature mode: `l2`
- Statistical object: `O4`
- Covariance: shared
- Shrinkage: `0.3`
- Prior temperature: `1.0`
- Residual reliability: disabled
- Weighted statistics: disabled
- Refinement: disabled

## Why R2B

Derma R3 was an aggressive redesign with ResNet34, larger inputs, CosFace, stronger SupCon, prototype balance, and stronger augmentation. It degraded sharply:

- Derma R2 HCR-O4-L2 accuracy: `0.7411471321695761`
- Derma R3 HCR-O4-L2 accuracy: `0.5486284289276808`

R2B therefore returns to the conservative R2 family.

## R2B Conservative Changes

R2 baseline:

- ResNet18
- ImageNet initialization
- 80 epochs
- Class-balanced sampler
- Weighted CE
- SupCon weight `0.1`
- Center separation weight `0.05`
- Checkpoint selection by validation O4-L2

R2B changes:

- ResNet18 retained
- Native DermaMNIST resolution retained
- Learning rate reduced from `1.0e-4` to `5.0e-5`
- SupCon reduced from `0.1` to `0.05`
- Center separation reduced from `0.05` to `0.03`
- Class-balanced sampler retained
- Weighted CE retained
- CosFace disabled
- Prototype balance disabled
- Early stopping support added, with patience `20`

## Configs

Main R2B training config:

`configs/hcr/encoder_training/dermamnist_feature_separable_resnet18_r2b.yaml`

Light ablation configs added but not executed:

- `configs/hcr/encoder_training/derma_r2b_ablation/dermamnist_resnet18_r2b_supcon00.yaml`
- `configs/hcr/encoder_training/derma_r2b_ablation/dermamnist_resnet18_r2b_supcon10.yaml`

Main protocol config:

`configs/hcr/main_protocol/dermamnist_labelskew_hcr_l2_o4_feature_separable_r2b.yaml`

## Training

Command:

```powershell
python tools\train_feature_separable_encoder.py --config configs\hcr\encoder_training\dermamnist_feature_separable_resnet18_r2b.yaml
```

Outputs:

- `checkpoints/dermamnist_resnet18_feature_separable_encoder_r2b.pt`
- `outputs/dermamnist_feature_separable_encoder_r2b_training_log.csv`
- `outputs/dermamnist_feature_separable_encoder_r2b_summary.csv`

Best checkpoint metadata:

- Encoder: `dermamnist_feature_separable_resnet18_r2b`
- Backbone: `resnet18`
- Non-oracle: `False` oracle flag is not used; `encoder_is_oracle=False`
- Uses test split: `False`
- Train data scope: `train_only`
- Checkpoint selection: `val_o4_l2_acc`
- Best epoch: `100`
- Best validation O4-L2 accuracy: `0.7437686939182453`
- Best validation balanced accuracy: `0.6204836231768317`
- Best validation linear probe accuracy: `0.7507477567298105`
- Best validation between/within ratio: `2.371769569929337`

## Encoder Sanity

R2B encoder sanity:

- Test linear probe accuracy: `0.7526184538653367`
- Test NCM accuracy: `0.7461346633416459`
- Test O4 raw accuracy: `0.7511221945137158`
- Test O4 L2 accuracy: `0.7466334164588528`
- Test between/within ratio: `2.2430797386671437`

Compared with R2:

- Linear probe: `0.7501246882793018` to `0.7526184538653367`
- O4 raw: `0.742643391521197` to `0.7511221945137158`
- O4 L2: `0.7506234413965087` to `0.7466334164588528`
- Between/within: `2.43362543086895` to `2.2430797386671437`

R2B improved linear probe and raw O4, but reduced O4-L2 and geometry.

## Main Protocol

Command:

```powershell
python run_hcr.py --config configs\hcr\main_protocol\dermamnist_labelskew_hcr_l2_o4_feature_separable_r2b.yaml
```

Outputs:

- `outputs/hcr_main_protocol_dermamnist_r2b_results.csv`
- `outputs/hcr_main_protocol_dermamnist_r2b_summary.csv`

Three-seed HCR-O4-L2 accuracy:

- Seed `42`: `0.7316708229426434`
- Seed `52`: `0.7316708229426434`
- Seed `62`: `0.7316708229426434`

Summary:

- Mean accuracy: `0.7316708229426435`
- Std accuracy: `0.0`
- Mean macro F1: `0.5974782252105159`
- Mean balanced accuracy: `0.640430109770363`
- Mean AUC: `0.7933027696390683`

## Historical Comparison

| stage | mean HCR acc | macro F1 | balanced acc | AUC |
|---|---:|---:|---:|---:|
| R1 | 0.715544 | 0.540574 | 0.637028 | 0.795770 |
| R2 | 0.741147 | 0.588053 | 0.603183 | 0.773964 |
| R3 | 0.548628 | 0.513002 | 0.601228 | 0.794384 |
| R2B | 0.731671 | 0.597478 | 0.640430 | 0.793303 |

R2B did not beat R2 on accuracy. However, R2B improved macro F1 and balanced accuracy relative to R2, restoring a more class-balanced behavior at the cost of total accuracy.

## Thresholds

- Beats R2 best accuracy `0.7411471321695761`: no
- Reaches `0.76`: no
- Reaches `0.80`: no
- Reaches `0.85`: no

Decision:

`Freeze Derma best = R2 for accuracy, while noting R2B improves class-balanced metrics.`

## Ablation Decision

The two R2B ablation configs were added but not executed. Since the main R2B run already consumed the final test evaluation and did not beat R2, launching and selecting additional ablations by test behavior would risk configuration selection leakage. Future ablations should be compared by validation O4-L2 and validation balanced accuracy only.

## Cleanup Confirmation

The R2B configs, outputs, and this report were checked for forbidden legacy-route strings and deprecated residual-mode strings. No matches were found.

## Next Stage

Recommended next stage:

`HCR-OFL-MAIN-PROTOCOL-FREEZE-R1`

Derma should be frozen as:

- Best accuracy result: R2 at `0.7411471321695761`
- Balanced-metric note: R2B improves macro F1 and balanced accuracy but not total accuracy
- Status: Derma remains a limitation / stress case
