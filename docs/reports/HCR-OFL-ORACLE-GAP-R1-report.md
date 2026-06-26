# HCR-OFL-ORACLE-GAP-R1 Report

## Stage Goal

Analyze the oracle-encoder gap between the trained checkpoint classifier and closed-form O4/LDA statistical boundaries.

## Alignment Context

Previous alignment showed centralized O4 and federated HCR-O4 match closely, so the main gap is not treated as a federated aggregation bug.

## CSV Consistency

New CSV outputs include run_id, timestamp, config path/hash, code version, and output_source. Main HCR result writing now computes hcr_boundary_delta as hcr_post_refinement_acc minus hcr_pre_refinement_acc immediately before CSV serialization.
Existing seed52 differences between main results and alignment CSV are different-run artifacts and must not be mixed as one experiment result. The refreshed main run is `pathmnist_labelskew_hcr_oracle_upper_bound_20260622_070105`; the refreshed alignment run is `hcr_oracle_boundary_alignment_20260622_064930`; the gap run is `hcr_oracle_gap_analysis_20260622_065535`.

## Head And Boundary Results

| mean direct head | mean linear probe | mean logistic L2 | mean LDA raw | mean LDA best | best mode | shrinkage | prior temp |
|---:|---:|---:|---:|---:|---|---:|---:|
| 0.897911 | 0.896657 | 0.896657 | 0.823259 | 0.908635 | l2 | 0.30 | 0.50 |

| seed | direct head | linear probe | logistic L2 | LDA raw | LDA best |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.897911 | 0.894150 | 0.894150 | 0.823259 | 0.908635 |
| 52 | 0.897911 | 0.901811 | 0.901811 | 0.823259 | 0.908635 |
| 62 | 0.897911 | 0.894011 | 0.894011 | 0.823259 | 0.908635 |

## Gap Decomposition

| gap | value |
|---|---:|
| gap_oracle_direct_minus_lda_raw | 0.074652 |
| gap_oracle_direct_minus_lda_best | -0.010724 |
| gap_linear_probe_minus_lda_raw | 0.073398 |
| gap_linear_probe_minus_lda_best | -0.011978 |
| gap_logistic_l2_minus_lda_best | -0.011978 |
| gap_oracle_direct_minus_linear_probe | 0.001253 |

## Judgment

Gap judgment: normalization / shrinkage / prior bottleneck.
Recommended next step: fold the selected LDA feature mode and shrinkage into the HCR-OFL main diagnostic path before changing the boundary family.
Refinement selection remains diagnostic-only; HCR default result should stay pre-refinement O4/LDA when validation-selected refinement harms test accuracy.
Recoverability weighting remains disabled for this gap analysis.

CSV artifact: outputs/hcr_oracle_gap_analysis.csv
