# HCR-OFL Information Loss Repair R1

## Why The Previous File Was Invalid

The previous `results/object_information_loss.csv` used qualitative placeholders for mean, covariance, and boundary reconstruction loss. That was not publication-grade quantitative evidence because the required fields were non-numeric.

## How Metrics Were Recomputed

This repair reloads each frozen encoder, extracts full train-split features, repartitions the same features with Dirichlet alpha values `[0.1, 0.3, 0.5, 1.0]` and seeds `[42, 52, 62, 72, 82]`, builds centralized full-train O4/LDA statistics, reconstructs O2/O3/O4/O5 federated objects from client statistics, and computes real norm differences.

Metrics:
- `mu_reconstruction_error`: Euclidean norm between federated and centralized class means.
- `covariance_reconstruction_error`: Frobenius norm between object-implied covariance and centralized shared covariance.
- `centralized_boundary_deviation`: Frobenius norm between object boundary weights and centralized O4/LDA weights.

## O2 vs O3 vs O4 vs O5

| Object | mu error | covariance error | boundary deviation | information loss | covariance instability |
|---|---:|---:|---:|---:|---:|
| O2 | 0.00000013 | 22.59637119 | 2162.65542690 | 2185.25279822 | 1.00000000 |
| O3 | 0.00000013 | 0.00706706 | 915.32573418 | 915.33393685 | 1.13548171 |
| O4 | 0.00000013 | 0.00000001 | 0.00020052 | 0.00423836 | 4.03769680 |
| O5 | 0.00000013 | 0.00724380 | 942.36991762 | 942.39439472 | 17.23317414 |

## Validation

- No NaN or non-finite values are present in the repaired CSV.
- O4 has the lowest centralized boundary deviation.
- O5 has the highest covariance instability.
- O2 has the highest aggregate information loss.

## O4 Minimal Loss Property

The repaired quantitative evidence supports O4 as the minimum-loss communication object for the strict one-shot HCR-OFL boundary: it retains shared covariance while avoiding the estimation instability of class-wise covariance.
