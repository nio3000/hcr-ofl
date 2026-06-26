| Object | Communication object | Server reconstruction | Path-LS | Path-QS | Derma-LS | Organ-LS | CIFAR10-LS | Interpretation |
|---|---|---|---:|---:|---:|---:|---:|---|
| O2 / NCM | counts + class means | nearest class mean | 66.95 | 66.99 | 32.68 | 62.45 | 28.22 | Compact but often insufficient without covariance. |
| O3 / Diag-G | counts + means + diagonal variances | diagonal Gaussian | 64.84 | 64.84 | 23.86 | 67.30 | 37.75 | Adds diagonal uncertainty but remains unstable on harder settings. |
| O4-base | counts + means + shared covariance | shared-covariance Gaussian boundary | 80.02 | 80.06 | 73.75 | 82.69 | 57.26 | Stable statistical-object diagnostic operating point in the reference hierarchy. |
| O4-final | counts + means + shared covariance | final shared-covariance Gaussian boundary | 80.19 | 80.20 | 73.78 | 82.69 | 57.23 | Stable reference variant; separate from current HCR-OFL main protocol. |
| O5 / QDA | counts + means + class-wise covariance | class-wise covariance Gaussian boundary | 60.05 | 60.02 | 32.83 | 70.04 | 25.88 | Richer but less estimable and not stronger than O4 in the reference hierarchy. |

Source note: all rows are Internal statistical-object diagnostics from `final_tables_freeze.md` and Supplementary Table S2. They are not current HCR-OFL encoder-optimized main-protocol results.
