| Object | Communication object | Server reconstruction | PathMNIST | DermaMNIST | OrganAMNIST | CIFAR-10 | Interpretation |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| O2 | counts + class means | nearest class mean / linear reconstruction | N/A | N/A | N/A | N/A | Same-protocol reference not found. |
| O3 | counts + class means + diagonal variances | diagonal Gaussian reconstruction | N/A | N/A | N/A | N/A | Same-protocol reference not found. |
| O4 | counts + class means + shared covariance | L2 shared-covariance statistical boundary | 90.36 | 78.40 | 94.00 | 93.11 | Stable frozen operating point. |
| O5 | counts + class means + class-wise covariance | class-wise covariance reconstruction | N/A | N/A | N/A | N/A | Richer and heavier object; same-protocol reference not found. |
