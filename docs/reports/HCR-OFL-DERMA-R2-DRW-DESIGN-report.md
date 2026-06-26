# HCR-OFL-DERMA-R2-DRW-DESIGN Report

## Stage Goal

This design stage prepares a conservative Derma R2-DRW route. It does not start another long run.

No encoder training or main-protocol experiment was executed in this design stage.

## Historical Recap

DermaMNIST history:

- R1 HCR-O4-L2 accuracy: about `0.7155`
- R2 HCR-O4-L2 accuracy: about `0.7411`
- R2B HCR-O4-L2 accuracy: about `0.7317`
- R3 HCR-O4-L2 accuracy: about `0.5486`

The best accuracy remains Derma R2. R2B improved macro-F1 and balanced accuracy but did not beat R2 accuracy. R3 degraded strongly.

## Why Not R3

The R3 route combined multiple aggressive changes:

- ResNet34
- Larger input resolution
- Angular-margin training head
- Stronger contrastive pressure
- Prototype balance
- Stronger augmentation

This combination likely over-regularized or destabilized the small, imbalanced Derma feature space. It also moved too far from the best observed R2 recipe.

## Why R2-DRW

R2-DRW keeps the strongest known Derma ingredients:

- ResNet18
- ImageNet initialization
- Native DermaMNIST resolution
- Conservative augmentation
- Validation O4-L2 checkpoint selection

It changes only the timing of class balancing. The goal is to learn a stable representation first, then apply minority-aware weighting later.

## DRW Design

R2-DRW uses two stages:

Stage 1, representation warmup:

- Epochs `1-50`
- Natural sampler
- Standard CE
- SupCon weight `0.03`
- Center separation weight `0.03`
- Weighted CE disabled

Stage 2, deferred re-weighting:

- Epochs `51-100`
- Class-balanced sampler enabled
- Weighted CE enabled
- SupCon weight `0.05`
- Center separation weight `0.03`

Checkpoint selection remains:

- Primary: `val_o4_l2_acc`
- Secondary: `val_balanced_acc`
- Tertiary: `val_linear_probe_acc`

## Training Script Change

`tools/train_feature_separable_encoder.py` was updated to parse a `drw` schedule. The change only affects training-time sampler and loss weights when `drw.enabled: true`; validation, test evaluation, and HCR main protocol behavior are unchanged.

Existing non-DRW configs keep their previous behavior.

## Main Config

R2-DRW main training config:

`configs/hcr/encoder_training/dermamnist_feature_separable_resnet18_r2_drw.yaml`

R2-DRW main protocol config:

`configs/hcr/main_protocol/dermamnist_labelskew_hcr_l2_o4_feature_separable_r2_drw.yaml`

## Design Placeholders

LDAM-DRW design placeholder:

`configs/hcr/encoder_training/derma_drw_ablation/dermamnist_resnet18_ldam_drw.yaml`

This config is marked `design_only_requires_ldam_implementation`.

Clean 64px DRW placeholder:

`configs/hcr/encoder_training/derma_drw_ablation/dermamnist_resnet18_64px_drw_clean.yaml`

This isolates resolution from the aggressive R3 components.

## Execution Status

- Encoder training executed: no.
- Main-protocol experiment executed: no.
- Existing result CSVs were not modified.
- Existing checkpoints were not modified.

## Manual Commands

After user confirmation, run:

```powershell
python tools\train_feature_separable_encoder.py --config configs\hcr\encoder_training\dermamnist_feature_separable_resnet18_r2_drw.yaml
```

Then run:

```powershell
python run_hcr.py --config configs\hcr\main_protocol\dermamnist_labelskew_hcr_l2_o4_feature_separable_r2_drw.yaml
```

## Decision Criteria

Compare with Derma R2 accuracy `0.7411`:

- `> 0.7411`: beats current Derma best
- `>= 0.76`: improved stress case
- `>= 0.80`: minimum Derma target
- `>= 0.85`: formal Derma pass

If R2-DRW does not beat R2, stop Derma accuracy chasing and freeze Derma best as R2.

## Cleanup Confirmation

The new configs, script change, and this report were checked for forbidden legacy-route strings and deprecated residual-mode strings. No matches were found.
