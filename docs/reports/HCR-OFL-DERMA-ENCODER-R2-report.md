# HCR-OFL-DERMA-ENCODER-R2 Report

## Stage Goal

This stage improves the DermaMNIST dataset-specific feature-separable encoder, then reruns the fixed HCR-O4-L2 main protocol for DermaMNIST label skew.

The HCR main protocol was unchanged:

- Method: `HCR-OFL`
- Algorithm: `l2_o4_lda`
- Feature mode: `l2`
- Statistical object: `O4`
- Shared covariance shrinkage: `0.3`
- Prior temperature: `1.0`
- Refinement: disabled
- Residual reliability: disabled
- Weighted statistics: disabled

## Derma R1 Baseline

DermaMNIST R1 did not pass:

- Mean HCR-O4-L2 accuracy: `0.7155444721529509`
- Test linear probe accuracy: `0.7680798004987531`
- Test NCM accuracy: `0.7341645885286783`
- Test O4 raw accuracy: `0.7610972568578553`
- Test O4 L2 accuracy: `0.7376558603491272`

The bottleneck remained frozen feature separability, not the HCR-O4-L2 reconstruction path.

## R2 Training Config

Main config:

`configs/hcr/encoder_training/dermamnist_feature_separable_resnet18_r2.yaml`

Key changes:

- Epochs: `80`
- Batch size: `128`
- Initialization: `imagenet_resnet18`
- Class-balanced sampler: enabled
- Weighted CE: enabled
- SupCon: implemented and enabled with weight `0.1`
- SupCon temperature: `0.07`
- Center separation weight: `0.05`
- Checkpoint selection: `val_o4_l2_acc`

Optional ablation configs were added but not executed in this stage.

## SupCon Implementation

SupCon was implemented in `tools/train_feature_separable_encoder.py` using L2-normalized batch features. Same-label samples are positives, different-label samples are negatives, and anchors without a positive in the batch are skipped.

## Checkpoint Metadata

Checkpoint:

`checkpoints/dermamnist_resnet18_feature_separable_encoder_r2.pt`

Verified fields:

- `model_state_dict`: present
- `encoder_state_dict`: present
- `temporary_head_state_dict`: present
- `feature_dim`: `512`
- `num_classes`: `7`
- `dataset`: `dermamnist`
- `backbone`: `resnet18`
- `encoder_name`: `dermamnist_feature_separable_resnet18_r2`
- `encoder_is_oracle`: `False`
- `uses_test_split`: `False`
- `encoder_train_data_scope`: `train_only`
- `checkpoint_selection`: `val_o4_l2_acc`
- `best_epoch`: `78`
- `best_val_o4_l2_acc`: `0.7437686939182453`
- `best_val_linear_probe_acc`: `0.7577268195413759`
- `best_val_between_within_ratio`: `2.487987989615831`
- `training_config`: present
- `initialization`: `imagenet_resnet18`

## Encoder Sanity

Final test summary:

- Test linear probe accuracy: `0.7501246882793018`
- Test NCM accuracy: `0.7476309226932668`
- Test O4 raw accuracy: `0.742643391521197`
- Test O4 L2 accuracy: `0.7506234413965087`
- Test between/within ratio: `2.43362543086895`

Compared with R1, O4-L2 improved from `0.7376558603491272` to `0.7506234413965087`, but linear probe decreased from `0.7680798004987531` to `0.7501246882793018`.

## HCR-O4-L2 Results

Main protocol config:

`configs/hcr/main_protocol/dermamnist_labelskew_hcr_l2_o4_feature_separable_r2.yaml`

Output:

- `outputs/hcr_main_protocol_dermamnist_r2_results.csv`
- `outputs/hcr_main_protocol_dermamnist_r2_summary.csv`

Three-seed accuracy:

- Seed `42`: `0.7411471321695761`
- Seed `52`: `0.7411471321695761`
- Seed `62`: `0.7411471321695761`

Summary:

- Mean accuracy: `0.7411471321695761`
- Std accuracy: `0.0`
- Mean macro F1: `0.5880526122043952`
- Mean balanced accuracy: `0.6031826773772038`
- Mean AUC: `0.7739641568397104`

## Comparison

DermaMNIST:

- R1 mean HCR-O4-L2 accuracy: `0.7155444721529509`
- R2 mean HCR-O4-L2 accuracy: `0.7411471321695761`
- Absolute improvement: `0.0256026600166252`

Other completed datasets:

- PathMNIST label skew: `0.9036211699164345`
- PathMNIST quantity skew: `0.9036211699164345`
- OrganAMNIST label skew: `0.940038249521881`
- CIFAR-10 label skew: `0.9311000000000001`

## Decision

DermaMNIST R2 did not reach the minimum target:

- Minimum target: `0.80`
- Ideal target: `0.85`
- Observed mean accuracy: `0.7411471321695761`

Conclusion:

`DermaMNIST remains bottlenecked by frozen feature separability.`

## Cleanup Confirmation

New configs, logs, CSVs, and this report were checked for legacy route residue and the deprecated residual mode string. No matches were found in the R2 Derma artifacts.

## Next Stage

Recommended next stage:

`HCR-OFL-DERMA-FAILURE-ANALYSIS-R1`

The next stage should analyze Derma class imbalance, class support under label skew, feature overlap, macro-F1, balanced accuracy, and AUC before launching another long encoder run.
