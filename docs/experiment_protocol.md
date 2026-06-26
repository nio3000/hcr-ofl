# HCR-OFL Experiment Protocol

HCR-OFL is the current mainline: Hybrid Communication-object Reconstruction for One-Shot Federated Learning.

Core rule:

```text
Residual estimates statistical reliability.
Statistics reconstruct the decision boundary.
```

Legacy parameter-residual aggregation is deprecated and not used as the current mainline. HCR-OFL uses residuals only for statistical reliability estimation, not for direct parameter fusion.

## Current Oracle Audit

Preferred command:

```bash
python tools/hcr_oracle_boundary_alignment.py --config configs/hcr/pathmnist_labelskew_hcr_oracle_upper_bound.yaml
```

The audit compares:

1. oracle checkpoint direct classifier;
2. centralized O4/LDA on all train features;
3. federated HCR-O4 unweighted statistics;
4. HCR-O4 before and after validation-selected refinement.

Centralized O4 is diagnostic only, not part of the strict federated protocol.
