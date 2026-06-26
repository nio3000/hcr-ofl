| Dataset | Partition | Encoder | Method | Acc | Macro-F1 | Balanced Acc | AUC | Role |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| PathMNIST | label skew alpha=0.1 | feature-separable ResNet18 | HCR-O4-L2 | 90.36 +/- 0.00 | 86.87 | 87.02 | 93.04 | main success |
| PathMNIST | quantity skew | feature-separable ResNet18 | HCR-O4-L2 | 90.36 +/- 0.00 | 86.87 | 87.02 | 93.04 | quantity-skew check |
| OrganAMNIST | label skew alpha=0.1 | feature-separable ResNet18 | HCR-O4-L2 | 94.00 +/- 0.00 | 93.48 | 93.28 | 96.40 | main success |
| CIFAR-10 | label skew alpha=0.1 | feature-separable ResNet18 | HCR-O4-L2 | 93.11 +/- 0.00 | 93.10 | 93.11 | 96.26 | external validation |
| DermaMNIST | label skew alpha=0.1 | R2-DRW switch60-fair | HCR-O4-L2 | 78.40 +/- 0.00 | 62.97 | 63.54 | 79.24 | improved stress case |
