# HCR-OFL-DERMA-FAILURE-ANALYSIS-R1 Report

## Stage Goal

This stage analyzes why DermaMNIST remains below the HCR-OFL main-protocol threshold after the Derma R2 encoder run.

No new encoder training was executed. No main-protocol experiment was rerun. Existing results and checkpoints were analyzed only.

## Reproducible Analysis

Added script:

`tools/hcr_derma_failure_analysis.py`

Added config:

`configs/hcr/analysis/derma_failure_analysis_r1.yaml`

Command:

```powershell
python tools\hcr_derma_failure_analysis.py --config configs\hcr\analysis\derma_failure_analysis_r1.yaml
```

Generated analysis files:

- `outputs/derma_failure_analysis/derma_r1_r2_summary.csv`
- `outputs/derma_failure_analysis/derma_class_distribution.csv`
- `outputs/derma_failure_analysis/derma_client_class_support.csv`
- `outputs/derma_failure_analysis/derma_r1_per_class_metrics.csv`
- `outputs/derma_failure_analysis/derma_r2_per_class_metrics.csv`
- `outputs/derma_failure_analysis/derma_r1_r2_per_class_delta.csv`
- `outputs/derma_failure_analysis/derma_r2_confusion_matrix.csv`
- `outputs/derma_failure_analysis/derma_r2_confusion_matrix_normalized.csv`
- `outputs/derma_failure_analysis/derma_top_confusions.csv`
- `outputs/derma_failure_analysis/derma_head_comparison.csv`
- `outputs/derma_failure_analysis/derma_val_test_gap.csv`
- `outputs/derma_failure_analysis/derma_feature_geometry.csv`
- `outputs/derma_failure_analysis/derma_per_class_geometry.csv`
- `outputs/derma_failure_analysis/derma_vs_passed_datasets.csv`

## R1 vs R2 Overall

From `derma_r1_r2_summary.csv`:

| metric | R1 | R2 | delta | interpretation |
|---|---:|---:|---:|---|
| HCR acc | 0.715544 | 0.741147 | +0.025603 | improved |
| HCR macro F1 | 0.540574 | 0.588053 | +0.047479 | improved |
| HCR balanced acc | 0.637028 | 0.603183 | -0.033845 | decreased |
| HCR AUC | 0.795770 | 0.773964 | -0.021806 | decreased |
| linear probe acc | 0.768080 | 0.750125 | -0.017955 | decreased |
| NCM acc | 0.734165 | 0.747631 | +0.013466 | improved |
| O4 raw acc | 0.761097 | 0.742643 | -0.018454 | decreased |
| O4 L2 acc | 0.737656 | 0.750623 | +0.012968 | improved |
| between/within ratio | 1.545353 | 2.433625 | +0.888272 | improved |

R2 improved HCR accuracy and O4-L2 accuracy, but hurt balanced accuracy, AUC, linear probe accuracy, and raw O4 accuracy. This means R2 improved some global geometry while still failing to improve class-balanced separability.

## Class Distribution

From `derma_class_distribution.csv`:

| class | train | val | test | train ratio |
|---:|---:|---:|---:|---:|
| 0 | 228 | 33 | 66 | 0.0325 |
| 1 | 359 | 52 | 103 | 0.0512 |
| 2 | 769 | 110 | 220 | 0.1097 |
| 3 | 80 | 12 | 23 | 0.0114 |
| 4 | 779 | 111 | 223 | 0.1112 |
| 5 | 4693 | 671 | 1341 | 0.6698 |
| 6 | 99 | 14 | 29 | 0.0141 |

Class `5` dominates DermaMNIST with about two thirds of the train split. Classes `3` and `6` are extremely small. This creates a setting where total accuracy can look acceptable while macro-F1 and balanced accuracy remain weak.

## Client Support Under Label Skew

The label-skew split with alpha `0.1` creates many missing or very low-support client-class pairs. In the generated `derma_client_class_support.csv`, minority classes frequently have per-client support below `5`, and many clients are missing a given class entirely.

This matters because HCR-O4-L2 receives full-client feature statistics, but minority class means and covariance terms still come from very little total support and highly uneven client distribution.

## Per-Class Metrics

From `derma_r2_per_class_metrics.csv`:

| class | support | precision | recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 66 | 0.4615 | 0.4545 | 0.4580 |
| 1 | 103 | 0.5221 | 0.5728 | 0.5463 |
| 2 | 220 | 0.5234 | 0.5091 | 0.5161 |
| 3 | 23 | 0.4783 | 0.4783 | 0.4783 |
| 4 | 223 | 0.4693 | 0.5830 | 0.5200 |
| 5 | 1341 | 0.8880 | 0.8516 | 0.8694 |
| 6 | 29 | 0.7778 | 0.7241 | 0.7500 |

The failure is class-imbalanced. Class `5` is strong, but classes `0`, `2`, `3`, and `4` have weak recall or F1. This explains why accuracy is `0.7411` while balanced accuracy is only `0.6032`.

## R1 to R2 Per-Class Delta

From `derma_r1_r2_per_class_delta.csv`:

- Improved F1: classes `1`, `3`, `4`, `5`, `6`
- Decreased F1: classes `0`, `2`
- Largest F1 gain: class `6`, `+0.1266`
- Class `0` recall decreased by `-0.1061`
- Class `2` recall decreased by `-0.0409`

R2 did not uniformly improve minority classes. It helped class `6`, but hurt class `0` and class `2` recall.

## Confusion Matrix Summary

Top confused class pairs from `derma_top_confusions.csv`:

| true | pred | count | ratio within true |
|---:|---:|---:|---:|
| 5 | 4 | 108 | 0.0805 |
| 4 | 5 | 61 | 0.2735 |
| 5 | 2 | 58 | 0.0433 |
| 2 | 5 | 57 | 0.2591 |
| 2 | 4 | 27 | 0.1227 |
| 0 | 1 | 15 | 0.2273 |
| 3 | 5 | 7 | 0.3043 |

The dominant overlap is among classes `2`, `4`, and `5`. O4-L2 also tends to absorb errors into the majority class `5`, especially for true class `2` and true class `4`.

## Head Comparison

From `derma_head_comparison.csv`:

| head | acc | gap to HCR |
|---|---:|---:|
| linear probe | 0.750125 | +0.008978 |
| NCM | 0.747631 | +0.006484 |
| O4 raw | 0.742643 | +0.001496 |
| O4 L2 | 0.750623 | +0.009476 |
| HCR O4-L2 | 0.741147 | 0.000000 |

Linear probe, NCM, O4 raw, O4 L2, and HCR O4-L2 are all clustered around `0.74-0.75`. This does not look like a severe closed-form O4/LDA boundary gap. The stronger signal is an encoder separability ceiling.

## Val-Test Gap

From `derma_val_test_gap.csv`:

| metric | val | test | test minus val |
|---|---:|---:|---:|
| O4 L2 acc | 0.743769 | 0.750623 | +0.006855 |
| linear probe acc | 0.757727 | 0.750125 | -0.007602 |
| between/within ratio | 2.487988 | 2.433625 | -0.054363 |

There is no strong signal that checkpoint selection overfit validation. The validation O4-L2 metric remains a reasonable selection rule. The issue is not val-test mismatch; it is low overall separability.

## Feature Geometry

From `derma_feature_geometry.csv`:

| split | between/within | nearest pair | nearest distance | farthest pair |
|---|---:|---|---:|---|
| train | 27.317349 | 4-5 | 0.725383 | 0-6 |
| val | 2.487988 | 0-1 | 0.382203 | 3-6 |
| test | 2.433625 | 0-1 | 0.389954 | 5-6 |

Train geometry is much cleaner than val/test geometry, which suggests the learned representation does not generalize enough for the hard Derma classes. On val/test, classes `0` and `1` are nearest, and classes `4` and `5` are also close at the per-class geometry level.

Compared with passed datasets:

- PathMNIST between/within ratio: `7.2399`
- OrganAMNIST between/within ratio: `12.6866`
- CIFAR-10 between/within ratio: `10.1016`
- DermaMNIST R2 between/within ratio: `2.4336`

Derma is far below the passed datasets in feature geometry.

## Dataset Comparison

From `derma_vs_passed_datasets.csv`:

| dataset | HCR acc | linear probe | O4 L2 | geometry | status |
|---|---:|---:|---:|---:|---|
| PathMNIST | 0.903621 | 0.903343 | 0.904318 | 7.239942 | passed |
| OrganAMNIST | 0.940038 | 0.939926 | 0.939645 | 12.686588 | passed |
| CIFAR-10 | 0.931100 | 0.932800 | 0.931800 | 10.101608 | passed |
| DermaMNIST R1 | 0.715544 | 0.768080 | 0.737656 | 1.545353 | failed |
| DermaMNIST R2 | 0.741147 | 0.750125 | 0.750623 | 2.433625 | failed |

The gap is not mainly between O4-L2 and linear probe. Derma's frozen feature ceiling itself is much lower than the passed datasets.

## Failure Classification

Selected conclusions:

### A. Encoder separability bottleneck

Condition met: linear probe, NCM, O4-L2, and HCR O4-L2 are all close and all below `0.80`.

Primary conclusion:

`Derma frozen feature separability is the main bottleneck.`

### C. Class imbalance / minority collapse

Condition met: overall accuracy is higher than macro-F1 and balanced accuracy, and minority classes have weak recall.

Secondary conclusion:

`Class imbalance and minority class collapse are major contributors.`

### D. Intrinsic visual ambiguity

Condition partially met: classes `2`, `4`, and `5` show persistent confusion, while classes `0` and `1` are geometrically close on validation and test.

Supporting conclusion:

`Derma class visual similarity and low-resolution feature extraction likely limit the current ResNet18 encoder.`

Rejected as primary:

`O4/LDA boundary bottleneck` is not the main failure mode, because linear probe and O4-L2 are close.

## Recommendation

Derma R3 is recommended, but it should not be a simple longer run.

R3 should prioritize:

- Stronger backbone such as ResNet34 or EfficientNet-B0.
- Higher input resolution if the pipeline can support it.
- Stronger SupCon setting, validated only on the validation split.
- Angular-margin temporary head or prototype-balanced objective.
- Class-balanced sampler and weighted CE retained.
- Macro-F1 or balanced accuracy as a secondary validation diagnostic.
- Checkpoint selection remains test-free, with `val_o4_l2_acc` as primary.

Method-side robustness may be worth exploring later for minority support, such as prototype-balanced statistics or prior correction, but the immediate evidence points first to encoder redesign.

## Cleanup Confirmation

The new script, config, generated CSVs, and report were checked for forbidden legacy-route strings and deprecated residual-mode strings. No matches were found.
