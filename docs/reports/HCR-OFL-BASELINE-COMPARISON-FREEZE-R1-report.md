# HCR-OFL-BASELINE-COMPARISON-FREEZE-R1 Report

## Scope

This stage freezes baseline-comparison, statistical-object, communication-complexity, paper-index, and Derma-history artifacts for the Results section. No new training, main-protocol run, Derma tuning, or CIFAR-100 run was performed.

## Files Read

Current main-protocol source:

- `outputs/hcr_main_protocol_frozen_summary.csv`

Search targets checked:

- `outputs/*fedavg*.csv`
- `outputs/*baseosfl*.csv`
- `outputs/*baseline*.csv`
- `outputs/*o2*.csv`
- `outputs/*o3*.csv`
- `outputs/*o4*.csv`
- `outputs/*object*.csv`
- `outputs/*comparison*.csv`
- `tables/*.md`
- `tables/*.tex`
- `docs/reports/*.md`
- `outputs/results_hcr_l2.csv`
- `outputs/hcr/*/results_hcr.csv`

Requested historical table files were not present:

- `final_tables_freeze.md`
- `final_tables_freeze.tex`
- `Supplementary Table S2. Same-protocol alignment with the closed-form Gaussian-head family.md`

## Source Layers

Layer A: current HCR-OFL main-protocol results.

- Source: `outputs/hcr_main_protocol_frozen_summary.csv`
- Status: complete, five frozen rows.

Internal statistical-object diagnostic baseline results.

- Same-protocol Param-FedAvg, BaseOSFL, O2, O3, and O5 reference artifacts were not found in the current workspace.
- Available oracle/path reports were treated as diagnostics only and were not copied into the baseline table.

This prevents mixing current HCR-OFL frozen results with older or incompatible evidence.

## Current Frozen Main Results

| Dataset | Partition | HCR-OFL Acc |
| --- | --- | ---: |
| PathMNIST | label skew | 90.36 |
| PathMNIST | quantity skew | 90.36 |
| OrganAMNIST | label skew | 94.00 |
| CIFAR-10 | label skew | 93.11 |
| DermaMNIST | label skew | 78.40 |

## Generated Artifacts

Baseline comparison:

- `outputs/hcr_baseline_comparison_frozen.csv`
- `tables/hcr_baseline_comparison_frozen_table.md`
- `tables/hcr_baseline_comparison_frozen_table.tex`

Statistical-object ablation:

- `outputs/hcr_statistical_object_ablation_frozen.csv`
- `tables/hcr_statistical_object_ablation_frozen_table.md`
- `tables/hcr_statistical_object_ablation_frozen_table.tex`

Communication complexity:

- `outputs/hcr_communication_complexity_frozen.csv`
- `tables/hcr_communication_complexity_frozen_table.md`
- `tables/hcr_communication_complexity_frozen_table.tex`

Paper table index:

- `tables/hcr_paper_table_index.md`

Derma optimization history:

- `outputs/derma_optimization_history_frozen.csv`
- `tables/derma_optimization_history_frozen_table.md`
- `tables/derma_optimization_history_frozen_table.tex`

## Baseline Comparison

The baseline comparison table uses HCR-OFL values from the frozen main-protocol summary. Baseline columns are `N/A` because same-protocol baseline result artifacts were not found. Gain over best baseline is therefore also `N/A`.

This is a conservative freeze: missing baselines are reported as missing and not imputed.

## Statistical-Object Ablation

The statistical-object ablation table includes O2, O3, O4, and O5 communication objects.

- O4 contains current frozen HCR-OFL main-protocol values.
- O2, O3, and O5 are marked `N/A` because same-protocol reference artifacts were not found.

Interpretation: O4 shared-covariance statistics remain the stable operating point in the current frozen HCR-OFL protocol. O2/O3/O5 should only be filled if same-protocol artifacts are later added.

## Communication Complexity

The communication table covers Param-FedAvg, BaseOSFL, O2, O3, O4, and O5. Example scalar counts use PathMNIST with `C=9` and `d=512`:

- O2: 4,617
- O3: 9,225
- O4: 266,761
- O5: 2,363,913

O4 is the current operating point: larger than O2/O3, but much smaller than class-wise covariance O5.

## Derma History

DermaMNIST final main-table result remains:

- R2-DRW switch60-fair
- Main-protocol accuracy: 78.40
- Validation primary: 78.56

Local-r3 candidates did not improve the primary validation criterion. switch55-fair is only a balanced-accuracy tradeoff and does not enter the main table. The aggressive R3 route is excluded.

## Checks

Fixed-protocol check:

- `method = HCR-OFL`
- `hcr_algorithm = l2_o4_lda`
- `feature_mode = l2`
- `statistical_object = O4`
- `covariance = shared`
- `cov_shrinkage = 0.3`
- `prior_temperature = 1.0`
- `refinement_enabled = false`
- `residual_reliability_enabled = false`
- `weighted_stats_enabled = false`

The current frozen summary satisfies these fields for all five rows.

No-test-selection check:

- Main frozen results are inherited from the frozen main-protocol summary.
- Derma switch60-fair was selected by validation-only primary metric.
- Local-r3 did not trigger a main-protocol run.

Legacy-route residue check:

- Newly generated artifacts were scanned for forbidden legacy markers.
- No generated table or report uses the legacy method as a current method name.

## Missing Baselines

Missing same-protocol artifacts:

- Param-FedAvg
- BaseOSFL
- O2 / NCM
- O3 / diagonal Gaussian
- O5 / class-wise covariance

These are not blockers for freezing the current HCR-OFL main results, but they limit the baseline comparison table. If needed, they should be produced in a separate, explicitly scoped stage.

## Paper Placement

Main paper:

1. Main-protocol frozen table.
2. Baseline comparison, with missing baselines clearly noted.
3. Communication complexity.
4. Derma stress-case discussion.

Supplementary:

1. Full statistical-object ablation.
2. Derma optimization history.
3. Encoder sanity checks.
4. Optional CIFAR-100 stress test only if later added.

## CIFAR-100

CIFAR-100 is not required for the current freeze. It may be useful as a future high-class-count stress test, but it should not block paper-results writing.

## Next Stage

Proceed to `HCR-OFL-PAPER-RESULTS-WRITING-R1`:

- write Results;
- write the Derma stress-case paragraph;
- write Discussion / Limitation;
- write main contributions;
- standardize HCR-OFL terminology.
