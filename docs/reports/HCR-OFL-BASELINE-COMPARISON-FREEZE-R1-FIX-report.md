# HCR-OFL-BASELINE-COMPARISON-FREEZE-R1-FIX Report

## 1. R1 File Check

R1 produced the expected baseline, statistical-object, communication-complexity, and Derma-history files, but the baseline comparison table was incomplete: Param-FedAvg, BaseOSFL, O2, O3, and O4 reference columns were left as `N/A`. The R1 statistical-object table also mixed the role of the current HCR-OFL main-protocol O4 result with the older diagnostic/statistical-object diagnostic hierarchy.

## 2. Why R1 Baseline Comparison Failed

The R1 pass treated the Internal diagnostic baselines as unavailable, even though `final_tables_freeze.md` and Supplementary Table S2 provide reference baseline and object-hierarchy values. R1 therefore underused existing frozen evidence and produced an empty comparison table.

## 3. Corrected Baseline Comparison

The corrected table is:

- `outputs/hcr_baseline_comparison_frozen.csv`
- `tables/hcr_baseline_comparison_frozen_table.md`
- `tables/hcr_baseline_comparison_frozen_table.tex`

HCR-OFL gains over the best Internal diagnostic baseline baseline are:

| Dataset | Partition | HCR-OFL | Best reference | Gain |
|---|---|---:|---:|---:|
| PathMNIST | label skew | 90.36 | 80.19 | +10.17 |
| PathMNIST | quantity skew | 90.36 | 87.63 | +2.73 |
| DermaMNIST | label skew | 78.40 | 73.78 | +4.62 |
| OrganAMNIST | label skew | 94.00 | 82.69 | +11.31 |
| CIFAR-10 | label skew | 93.11 | 57.26 | +35.85 |

## 4. Current Main Protocol / Internal Diagnostic Separation

The current HCR-OFL main protocol is from `outputs/hcr_main_protocol_frozen_summary.csv`. It remains fixed at PathMNIST label skew 90.36, PathMNIST quantity skew 90.36, OrganAMNIST label skew 94.00, CIFAR-10 label skew 93.11, and DermaMNIST label skew 78.40.

Internal diagnostic baselines come from `final_tables_freeze.md` and Supplementary Table S2. They are used for reference comparison, statistical-object hierarchy evidence, and communication-object sufficiency evidence. Internal diagnostic baselines are not current HCR-OFL encoder-optimized main-protocol results.

## 5. Object Hierarchy Reference

The new reference hierarchy table is:

- `outputs/hcr_object_hierarchy_reference_frozen.csv`
- `tables/hcr_object_hierarchy_reference_frozen_table.md`
- `tables/hcr_object_hierarchy_reference_frozen_table.tex`

The table keeps O2, O3, O4-base, O4-final, and O5/QDA as internal statistical-object diagnostic entries. O4 is the stable diagnostic operating point in the reference hierarchy. O5 is richer but less estimable and does not improve over O4 in the main reference settings. O2/O3 are compact but often insufficient.

## 6. Communication Complexity

The communication table was checked and corrected:

- `outputs/hcr_communication_complexity_frozen.csv`
- `tables/hcr_communication_complexity_frozen_table.md`
- `tables/hcr_communication_complexity_frozen_table.tex`

At `C=9, d=512`, O2 = 4,617, O3 = 9,225, O4 = 266,761, and O5 = 2,363,913 scalars. Param-FedAvg is a full-model upload baseline, BaseOSFL is implementation-dependent and model-scale, O4 is the stable operating point, and O5 is much heavier but not stronger in the reference hierarchy.

## 7. Derma Optimization History

The Derma optimization history files are retained:

- `outputs/derma_optimization_history_frozen.csv`
- `tables/derma_optimization_history_frozen_table.md`
- `tables/derma_optimization_history_frozen_table.tex`

The final main table uses `R2-DRW switch60-fair = 78.40`. LOCAL-R3 candidates did not improve primary validation O4-L2. `switch55-fair` is a balanced-tradeoff candidate only and is not adopted. The R3 aggressive route failed and remains excluded.

## 8. Paper Placement

Main paper:

1. Main-protocol frozen table.
2. Baseline comparison against Internal diagnostic baselines.
3. Communication complexity table.
4. Derma stress-case paragraph.

Supplementary:

1. Full object hierarchy reference table.
2. Derma optimization history.
3. Encoder sanity checks.
4. Local-r3 validation-only tuning record.

## 9. Checks

No new experiment was run. No training, test execution, Derma tuning, CIFAR-100 run, refinement, residual reliability, or recoverability weighting was introduced.

No test-selection was used. The Derma selection remains validation-only, and no test result was used to reverse-select a configuration.

The HCR protocol remains fixed: `HCR-OFL / l2_o4_lda / l2 / O4 / shared covariance`, with covariance shrinkage 0.3, prior temperature 1.0, refinement disabled, residual reliability disabled, and weighted statistics disabled.

Legacy-route residue check: internal diagnostic values are explicitly marked as references. They are not described as current HCR-OFL encoder-optimized main-protocol experiments, and the current HCR-OFL O4 main result is not inserted into the object hierarchy ablation table.

## 10. Next Stage

R1-FIX is ready to enter `HCR-OFL-PAPER-RESULTS-WRITING-R1`, with goals to write the Results section, baseline-comparison paragraph, communication-object sufficiency paragraph, Derma stress-case paragraph, Discussion/Limitation, and unified HCR-OFL terminology.
