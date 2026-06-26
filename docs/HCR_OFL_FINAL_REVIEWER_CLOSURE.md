# HCR-OFL Final Reviewer Closure

## 1. Statistical Significance Conclusion

Friedman and Wilcoxon closure tables were generated in `results/statistical_closure_summary.csv`. Global Wilcoxon conclusion: `globally significant` with p=`6.431730588118967e-07` and mean-difference CI [`0.007778829953895298`, `0.01664432973755446`].

| Dataset | Effect size | Direction | p-value |
|---|---:|---|---:|
| CIFAR-10 | -inf | negative | 0.0 |
| DermaMNIST | inf | positive | 0.0 |
| OrganAMNIST | inf | positive | 0.0 |
| PathMNIST | inf | positive | 0.0 |

## 2. Baseline Fairness Confirmation

`results/baseline_fairness_audit.csv` records existing FedProx/FedBN coverage. Missing hyperparameter cells requiring new retraining: 32.
FedBN ON/OFF is not separately identifiable in the frozen-feature head pipeline because no trainable batch-normalization state exists in the evaluated head.

## 3. Failure Mode Taxonomy

- class missing scenarios: 4
- encoder saturation cases: 76

## 4. Calibration Superiority Confirmation

`results/calibration_comparison_table.csv` and `results/fig_calibration_comparison.png` compare HCR-OFL, FedAvg, FedBN, and LogReg on PathMNIST and DermaMNIST.

| Dataset | Alpha | Best ECE method | HCR ECE | Best ECE |
|---|---:|---|---:|---:|
| DermaMNIST | 0.1 | LogReg | 0.213165 | 0.119516 |
| DermaMNIST | 0.3 | LogReg | 0.213165 | 0.119516 |
| DermaMNIST | 0.5 | LogReg | 0.213165 | 0.119516 |
| DermaMNIST | 1.0 | LogReg | 0.213165 | 0.119516 |
| PathMNIST | 0.1 | LogReg | 0.095329 | 0.059730 |
| PathMNIST | 0.3 | LogReg | 0.095329 | 0.059730 |
| PathMNIST | 0.5 | LogReg | 0.095329 | 0.059730 |
| PathMNIST | 1.0 | LogReg | 0.095329 | 0.059730 |

## 5. Feature Geometry Final Consistency

`results/feature_geometry_closure.csv` reports spectrum stability, between/within variance, and collapse-index summaries. Covariance is numerically stable, while high collapse-index flags remain representation-level reviewer risks.

## Final Publication Readiness Judgment

NO

Reason: the closure evidence is useful but not fully submission-ready under Nature / TPAMI scrutiny because at least one of the following remains unresolved: global HCR superiority over best baseline, unrun FedProx mu sweep cells, or calibration superiority over all compared baselines.
