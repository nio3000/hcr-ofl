# HCR-OFL O4 Theoretical Validation

## Objective

This validation explains why O4 is the canonical communication object for strict one-shot federated classification in HCR-OFL, using existing frozen experimental outputs only.

## 1. Why O2 Is Under-Expressive

O2 communicates class counts and means. The object sufficiency curve shows that O2 is compact, but it loses covariance structure. Its boundary is therefore nearest-mean-like and cannot express the shared uncertainty geometry required by the LDA-style HCR boundary.

## 2. Why O3 Is Insufficient Covariance

O3 adds diagonal variances, but omits cross-feature covariance. The frozen object hierarchy shows that O3 does not reliably improve over O2 and remains below O4 on the object-ablation tasks. This supports the interpretation that diagonal variance is not enough for the feature geometry induced by the frozen encoder.

## 3. Why O5 Is Over-Parameterized Unstable

O5 transmits class-wise covariance. It is more expressive than O4, but its communication cost is much larger and its empirical object-hierarchy accuracy is lower. The interpretation is estimability failure: per-class covariance is too expensive and too sample-sensitive under strict one-shot non-IID partitions.

## 4. Why O4 Is The Optimal Fixed Point

O4 keeps class means plus one shared covariance. In the R2 full grid, O4/HCR shows mean seed standard deviation `0.0` and mean alpha sensitivity `0.0` across the observed HCR rows, with mean covariance condition number `1.1329836375578948`. This is the observed stable point where covariance is represented but still estimable.

## 5. One-Shot Sufficiency Verification

The tested protocol is strict one-shot. Iterative refinement remains disabled, so no multi-round gain is claimed. The closure table records zero iterative gain by protocol rather than a simulated improvement.

## Failure-Mode Context

- class missing scenarios: 4
- encoder saturation cases: 76

## Final Statement

O4 is the stable expressivity-estimability equilibrium under strict one-shot FL.

This statement is supported as a theoretical and empirical explanation of the frozen HCR-OFL evidence. It should not be overstated as universal dominance over every frozen-feature classifier baseline, because earlier closure evidence found CIFAR-10 and calibration caveats against Logistic Regression.
