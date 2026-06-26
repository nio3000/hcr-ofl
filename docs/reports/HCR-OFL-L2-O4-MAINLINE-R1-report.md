# HCR-OFL-L2-O4-MAINLINE-R1 Report

## Stage Goal

Connect L2-normalized O4/LDA with covariance shrinkage to the HCR-OFL oracle mainline, then rerun the oracle encoder upper-bound setting with three seeds.

## Previous Gap Finding

The previous oracle gap analysis showed raw O4/LDA at 0.823259 accuracy, while L2-normalized O4/LDA was around the oracle-head range. The gap was therefore caused mainly by raw feature geometry and feature-scale mismatch, not by additive statistical object reconstruction itself.

## L2 Feature Placement

L2 normalization is applied inside client-side feature-statistics construction:

```text
encoder feature extraction -> per-sample L2 normalization -> client statistics -> server aggregation -> O4/LDA head
```

Each client still uploads only class counts, class sums, and second-moment statistics. No raw features or raw data are uploaded.

## O4/LDA Settings

The mainline configuration uses:

| setting | value |
|---|---:|
| feature mode | l2 |
| L2 eps | 1e-12 |
| covariance type | shared |
| covariance shrinkage | 0.3 |
| prior temperature | 1.0 |

The prior temperature is fixed from config, not selected from test results.

## Disabled Components

Refinement is disabled by default for this run. Post-refinement fields are schema-compatible copies of pre-refinement metrics and do not indicate that refinement was used.

Residual reliability weighting is also disabled. Class weights are all 1.0, and the run uses unweighted L2-O4 statistical aggregation.

## Results

Artifact: `outputs/results_hcr_l2.csv`

| seed | pre acc | post acc | macro F1 | balanced acc | AUC | delta |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.905153 | 0.905153 | 0.873693 | 0.876651 | 0.933955 | 0.000000 |
| 52 | 0.905153 | 0.905153 | 0.873693 | 0.876651 | 0.933955 | 0.000000 |
| 62 | 0.905153 | 0.905153 | 0.873693 | 0.876651 | 0.933955 | 0.000000 |

Mean accuracy: 0.905153. Standard deviation: 0.000000.

## Comparisons

| reference | accuracy | difference |
|---|---:|---:|
| raw O4/LDA previous result | 0.823259 | +0.081894 |
| oracle direct head previous result | 0.897911 | +0.007242 |

## CSV Consistency

The CSV includes run metadata: `run_id`, `timestamp`, `config_path`, `config_hash`, `code_version_or_git_head`, and `output_source`.

For every seed:

```text
hcr_boundary_delta = hcr_post_refinement_acc - hcr_pre_refinement_acc = 0.0
```

## Legacy Residue Check

The new config, CSV, and report were checked for old route fields and old route naming. The scan returned no matches for the forbidden legacy markers.

## Judgment

The oracle upper-bound hypothesis passes for this stage: oracle encoder + L2-normalized O4/LDA statistical boundary reaches mean accuracy above 90%.

This verifies the oracle encoder plus L2-normalized O4/LDA statistical boundary only. Residual reliability weighting remains unverified, and the non-oracle shared encoder problem remains open.

## Next Stage

Proceed to HCR-OFL-NONORACLE-ENCODER-SEARCH-R1: search for a practical non-oracle shared encoder with frozen feature separability.
