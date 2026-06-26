# HCR-OFL-FEATURE-SEPARABLE-ENCODER-R1 Report

## Scope

This stage trained a train-only, non-oracle, feature-separable ResNet18 encoder for HCR-OFL, then evaluated it with the strict HCR-O4-L2 protocol.

The R1 training objective used a simplified feature-separation loss:

- Cross entropy temporary head loss.
- Center separation loss on L2-normalized features.
- Supervised contrastive loss was configured as `0.0` and omitted in R1.

## Modified And Generated Files

- Added `tools/train_feature_separable_encoder.py`.
- Added `configs/hcr/encoder_training/pathmnist_feature_separable_resnet18.yaml`.
- Added `configs/hcr/nonoracle_encoder_search/pathmnist_hcr_l2_o4_feature_separable_encoder.yaml`.
- Updated `tools/hcr_nonoracle_encoder_search.py` to accept explicit detail and summary output paths.
- Generated `checkpoints/pathmnist_resnet18_feature_separable_encoder.pt`.
- Generated `outputs/feature_separable_encoder_training_log.csv`.
- Generated `outputs/feature_separable_encoder_summary.csv`.
- Generated `outputs/hcr_nonoracle_encoder_search_after_feature_separable.csv`.
- Generated `outputs/hcr_nonoracle_encoder_summary_after_feature_separable.csv`.

## Training Command

```powershell
python tools\train_feature_separable_encoder.py --config configs\hcr\encoder_training\pathmnist_feature_separable_resnet18.yaml
```

Training used only the PathMNIST train split. The validation split selected the checkpoint. The test split was used only for final evaluation.

## Training Summary

- Encoder: `feature_separable_resnet18`.
- Backbone: `resnet18`.
- Initialization: `imagenet_resnet18`.
- Epochs: `12`.
- Batch size: `256`.
- Optimizer: `AdamW`.
- Best epoch: `9`.
- Best validation O4-L2 accuracy: `0.9856057576969213`.
- Best validation linear probe accuracy: `0.9857057177129148`.
- Best validation between/within ratio: `21.70775394599288`.

The center separation term is optimized as a separation-promoting objective, so the aggregate training loss can become negative when the separation term dominates. The temporary head cross entropy remained positive and the validation metrics were used for selection.

## Checkpoint Metadata

Checkpoint: `checkpoints/pathmnist_resnet18_feature_separable_encoder.pt`

Verified metadata fields:

- `model_state_dict`: present, `122` tensors.
- `encoder_state_dict`: present, `120` tensors.
- `temporary_head_state_dict`: present, `2` tensors.
- `feature_dim`: `512`.
- `num_classes`: `9`.
- `dataset`: `pathmnist`.
- `backbone`: `resnet18`.
- `encoder_name`: `feature_separable_resnet18`.
- `encoder_is_oracle`: `False`.
- `uses_test_split`: `False`.
- `encoder_train_data_scope`: `train_only`.
- `checkpoint_selection`: `val_o4_l2_acc`.
- `best_epoch`: `9`.
- `training_config`: present.
- `initialization`: `imagenet_resnet18`.

## Frozen Encoder Sanity

Final test summary from `outputs/feature_separable_encoder_summary.csv`:

- Test linear probe accuracy: `0.9033426183844011`.
- Test NCM accuracy: `0.9045961002785515`.
- Test O4 raw accuracy: `0.8938718662952646`.
- Test O4 L2 accuracy: `0.9043175487465182`.
- Test between/within ratio: `7.239941820361099`.

## HCR-O4-L2 Evaluation

Command:

```powershell
python tools\hcr_nonoracle_encoder_search.py --config_dir configs\hcr\nonoracle_encoder_search --detail_output outputs\hcr_nonoracle_encoder_search_after_feature_separable.csv --summary_output outputs\hcr_nonoracle_encoder_summary_after_feature_separable.csv
```

Strict settings:

- HCR algorithm: `l2_o4_lda`.
- Feature mode: `l2`.
- Refinement: disabled.
- Validation selection: disabled.
- Weighted statistics: disabled.
- Seeds: `42`, `52`, `62`.

Three-seed HCR accuracy:

- Seed `42`: `0.9043175487465182`.
- Seed `52`: `0.9043175487465182`.
- Seed `62`: `0.9043175487465182`.

Summary:

- Mean HCR accuracy: `0.9043175487465182`.
- Std HCR accuracy: `0.0`.
- Mean macro F1: `0.8705936597927314`.
- Mean balanced accuracy: `0.8726563093565085`.
- Mean AUC: `0.9488725252831672`.
- Mean covariance condition number: `1.163103265094019`.

## Comparison

After adding the trained encoder:

- Feature-separable ResNet18: mean HCR accuracy `0.9043175487465182`.
- ImageNet ResNet18: mean HCR accuracy `0.7172701949860724`.
- Reptile meta-init: mean HCR accuracy `0.5307799442896936`.
- Oracle HCR-O4-L2 reference: mean accuracy `0.9051532033426183`.

Gaps:

- Gap to oracle HCR-O4-L2: `0.0008356545961001327`.
- Gap to oracle direct-head reference: `-0.006406685236768794`.

## Decision

The feature-separable encoder passes the required `0.85` mean HCR accuracy threshold.

Recommendation: enter `MAIN-PROTOCOL` with `feature_separable_resnet18` as the non-oracle HCR encoder.

## Validation

Completed checks:

- Training script compile check passed.
- Search script compile check passed.
- Checkpoint metadata inspection passed.
- After-search detail and summary CSVs were generated successfully.

