# HCR-OFL-MAIN-PROTOCOL-FREEZE-R1 Report

## Scope

This stage freezes the HCR-OFL main-protocol results for PathMNIST, OrganAMNIST, CIFAR-10, and DermaMNIST. No new encoder training or main-protocol experiment was run.

## Frozen Main Table

Artifacts:

- `outputs/hcr_main_protocol_frozen_summary.csv`
- `tables/hcr_main_protocol_frozen_table.md`
- `tables/hcr_main_protocol_frozen_table.tex`

| Dataset | Partition | Encoder | Acc | Macro-F1 | Balanced Acc | AUC |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| PathMNIST | label skew alpha=0.1 | feature-separable ResNet18 | 90.36 | 86.87 | 87.02 | 93.04 |
| PathMNIST | quantity skew | feature-separable ResNet18 | 90.36 | 86.87 | 87.02 | 93.04 |
| OrganAMNIST | label skew alpha=0.1 | feature-separable ResNet18 | 94.00 | 93.48 | 93.28 | 96.40 |
| CIFAR-10 | label skew alpha=0.1 | feature-separable ResNet18 | 93.11 | 93.10 | 93.11 | 96.26 |
| DermaMNIST | label skew alpha=0.1 | R2-DRW switch60-fair | 78.40 | 62.97 | 63.54 | 79.24 |

## Result Sources

- PathMNIST label skew: `outputs/hcr_main_protocol_pathmnist_labelskew.csv`
- PathMNIST quantity skew: `outputs/hcr_main_protocol_pathmnist_quantityskew.csv`
- OrganAMNIST label skew: `outputs/hcr_main_protocol_organamnist_results.csv`
- CIFAR-10 label skew: `outputs/hcr_main_protocol_cifar10_results.csv`
- DermaMNIST label skew: `outputs/hcr_main_protocol_dermamnist_r2_drw_ablation_r2_selected_results.csv`

The PathMNIST, OrganAMNIST, and CIFAR-10 source summary files were not all present, so the frozen summary was computed directly from the three-row result CSV files.

## Derma Freeze

DermaMNIST underwent conservative encoder optimization after the initial R2 result. The final adopted configuration is R2-DRW switch60-fair, selected by validation-only O4-L2 accuracy. It improves DermaMNIST from 74.11% to 78.40%. Subsequent local-r3 tuning did not improve the primary validation criterion, so no further main-protocol result is adopted.

DermaMNIST 最终采用 R2-DRW switch60-fair。该配置由 validation-only O4-L2 指标选择，将 Derma 从 74.11% 提升到 78.40%。后续 local-r3 局部微调没有刷新 primary validation O4-L2，因此不进入主表。

The local-r3 tie-break candidate switch55-fair had higher validation balanced accuracy, but its primary validation O4-L2 accuracy was lower than switch60-fair. It is therefore not adopted.

## Protocol Field Check

All frozen source CSVs satisfy the fixed HCR main protocol:

- `method`: `HCR-OFL`
- `hcr_algorithm`: `l2_o4_lda`
- `hcr_feature_mode`: `l2`
- `hcr_statistical_object`: `O4`
- `hcr_covariance_type`: `shared`
- `hcr_cov_shrinkage`: `0.3`
- `hcr_prior_temperature`: `1.0`
- `hcr_refinement_enabled`: `False`
- `hcr_residual_reliability_enabled`: `False`
- `hcr_weighted_stats_enabled`: `0.0`

No blocking protocol-field issue was found.

## Encoder Scope

All frozen rows use frozen non-oracle train-only encoders. Derma uses:

- Encoder: `dermamnist_feature_separable_resnet18_r2_drw_switch60_fair`
- Checkpoint: `checkpoints/dermamnist_resnet18_feature_separable_encoder_r2_drw_switch60_fair.pt`

No test-selection adoption was performed. Derma local-r3 did not enter the main table because it did not improve primary validation O4-L2.

## Zero-Variance Explanation

The zero standard deviation across partition seeds is expected under full-participation strict one-shot additive statistics. Since all clients participate and upload complete sufficient statistics, the server reconstructs the same global statistical object as long as the global training set is unchanged. Partition heterogeneity affects local support patterns but not the exact additive global object in this full-participation setting.

三种子 0 方差不是实验无效，而是 full-client additive statistics 的预期现象。所有 client 都参与并上传完整统计对象时，只要全局训练集不变，server 得到的全局统计对象一致。partition seed 改变的是 client 内部分布，不改变 full-participation additive aggregation 的最终全局对象。

## Missing Experiments

No required frozen main-protocol result is missing. CIFAR-100 is not part of the current frozen main table and should be considered optional future work, not a blocker.

## Submission Table Recommendation

Use `tables/hcr_main_protocol_frozen_table.tex` as the current paper main table. The table should be paired with baseline and statistical-object ablation tables in the next freeze stage.

## Legacy Residue Check

New frozen artifacts were checked for legacy-route residue. No issue was found in the generated frozen summary, Markdown table, LaTeX table, or this report.

## Next Stage

Proceed to `HCR-OFL-BASELINE-COMPARISON-FREEZE-R1`:

- summarize Param-FedAvg, BaseOSFL, O2, O3, O4 raw, and O4 L2;
- quantify the advantage of HCR-OFL over parameter averaging and lower-order statistical objects;
- generate baseline-comparison and ablation tables for the paper results section.
