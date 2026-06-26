| Dataset | Partition | Param-FedAvg | Param-BaseOSFL | O2 / NCM | O3 / Diag-G | O4-base | O4-final | O5 / QDA | HCR-OFL | Best reference | Gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PathMNIST | label skew | 44.47 | 74.70 | 66.95 | 64.84 | 80.02 | 80.19 | 60.05 | 90.36 | 80.19 | +10.17 |
| PathMNIST | quantity skew | 87.63 | 79.05 | 66.99 | 64.84 | 80.06 | 80.20 | 60.02 | 90.36 | 87.63 | +2.73 |
| DermaMNIST | label skew | 66.88 | 70.89 | 32.68 | 23.86 | 73.75 | 73.78 | 32.83 | 78.40 | 73.78 | +4.62 |
| OrganAMNIST | label skew | 54.10 | 67.55 | 62.45 | 67.30 | 82.69 | 82.69 | 70.04 | 94.00 | 82.69 | +11.31 |
| CIFAR-10 | label skew | 10.00 | 34.56 | 28.22 | 37.75 | 57.26 | 57.23 | 25.88 | 93.11 | 57.26 | +35.85 |

Layer note: Param-FedAvg, Param-BaseOSFL, O2/O3/O4/O5 columns are Internal statistical-object diagnostic baselines from `final_tables_freeze.md` and Supplementary Table S2. HCR-OFL values are Layer A current main-protocol frozen results from `outputs/hcr_main_protocol_frozen_summary.csv`.
