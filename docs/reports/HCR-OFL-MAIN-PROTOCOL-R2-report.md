# HCR-OFL-MAIN-PROTOCOL-R2 Report

## Stage Goal

R2 fixes the main-protocol residual mode record and prepares dataset-specific feature-separable encoder configs for DermaMNIST, OrganAMNIST, and CIFAR-10.

No long training or main-protocol experiment was executed in this stage.

## R1 PathMNIST Conclusion

PathMNIST Priority 1 is treated as passed:

- Label skew alpha `0.1`: HCR-O4-L2 accuracy `90.36 +/- 0.00%`.
- Quantity skew: HCR-O4-L2 accuracy `90.36 +/- 0.00%`.
- Encoder: `feature_separable_resnet18`.
- Encoder checkpoint: `checkpoints/pathmnist_resnet18_feature_separable_encoder.pt`.
- Encoder status: non-oracle, train-only, validation-selected.

The HCR-OFL main protocol is validated on PathMNIST under full-client strict one-shot statistical object reconstruction.

## Residual Mode Fix

The disabled residual-reliability branch now records:

```text
hcr_residual_reliability_mode = disabled_main_protocol
```

This is enforced in the HCR generation path rather than by hand-editing result files. Main-protocol configs also set `residual_reliability_mode: disabled_main_protocol` in both the `hcr` and `hybrid` sections.

## Encoder Training Configs

Added dataset-specific training configs:

- `configs/hcr/encoder_training/dermamnist_feature_separable_resnet18.yaml`
- `configs/hcr/encoder_training/organamnist_feature_separable_resnet18.yaml`
- `configs/hcr/encoder_training/cifar10_feature_separable_resnet18.yaml`

All three configs keep:

- `encoder_is_oracle = false`
- `uses_test_split = false`
- `encoder_train_data_scope = train_only`
- `checkpoint_selection = val_o4_l2_acc`

## Main Protocol Configs

Added dataset-specific main-protocol configs:

- `configs/hcr/main_protocol/dermamnist_labelskew_hcr_l2_o4_feature_separable.yaml`
- `configs/hcr/main_protocol/organamnist_labelskew_hcr_l2_o4_feature_separable.yaml`
- `configs/hcr/main_protocol/cifar10_labelskew_hcr_l2_o4_feature_separable.yaml`

Each formal config points to its own dataset-specific checkpoint and uses:

- Method: `HCR-OFL`
- Algorithm: `l2_o4_lda`
- Feature mode: `l2`
- Statistical object: `O4`
- Covariance: shared
- Shrinkage: `0.3`
- Prior temperature: `1.0`
- Refinement: disabled
- Residual reliability: disabled
- Weighted statistics: disabled

CIFAR-10 data format correction:

- CIFAR-10 uses `source: local_archive`.
- CIFAR-10 uses `format: cifar10_tar_gz`.
- CIFAR-10 archive path is `data/cifar-10-python.tar.gz`.
- The loader reuses `torchvision.datasets.CIFAR10` after checking the local archive or extracted directory.
- Automatic download remains disabled.

## Execution Status

- Training executed: no.
- Main-protocol experiment executed: no.
- Current stage generated configs and code-field fixes only.
- No synthetic DermaMNIST, OrganAMNIST, or CIFAR-10 results were generated.

## Manual Commands

Train dataset-specific encoders:

```powershell
python tools\train_feature_separable_encoder.py --config configs\hcr\encoder_training\dermamnist_feature_separable_resnet18.yaml
python tools\train_feature_separable_encoder.py --config configs\hcr\encoder_training\organamnist_feature_separable_resnet18.yaml
python tools\train_feature_separable_encoder.py --config configs\hcr\encoder_training\cifar10_feature_separable_resnet18.yaml
```

Run formal main protocol after the matching checkpoint exists:

```powershell
python run_hcr.py --config configs\hcr\main_protocol\dermamnist_labelskew_hcr_l2_o4_feature_separable.yaml
python run_hcr.py --config configs\hcr\main_protocol\organamnist_labelskew_hcr_l2_o4_feature_separable.yaml
python run_hcr.py --config configs\hcr\main_protocol\cifar10_labelskew_hcr_l2_o4_feature_separable.yaml
```

## Cleanup Confirmation

New R2 configs and this report use HCR-only naming and do not introduce legacy protocol fields. The disabled residual mode is fixed at generation time.

## Next Step

After manual runs, review:

- `outputs/dermamnist_feature_separable_encoder_summary.csv`
- `outputs/organamnist_feature_separable_encoder_summary.csv`
- `outputs/cifar10_feature_separable_encoder_summary.csv`
- `outputs/hcr_main_protocol_dermamnist_results.csv`
- `outputs/hcr_main_protocol_organamnist_results.csv`
- `outputs/hcr_main_protocol_cifar10_results.csv`

Then enter `HCR-OFL-MAIN-PROTOCOL-R2-RESULTS-REVIEW`.
