# HCR-OFL Main Protocol Configs

1. This directory contains the official run configurations for `HCR-OFL-MAIN-PROTOCOL-R1`.
2. Priority 1 contains only PathMNIST label skew and PathMNIST quantity skew.
3. The encoder is fixed to `feature_separable_resnet18`.
4. The encoder is non-oracle, train-only, and validation-selected.
5. The HCR main flow is fixed to L2-O4-LDA with `shrinkage=0.3`.
6. Refinement is disabled by default.
7. Recoverability weighting is disabled by default.
8. Derma / Organ / CIFAR require dataset-specific encoders before becoming official runs.
9. Legacy compatibility entry points are not the preferred path for these configs.
10. New results must use HCR-only fields and must not emit legacy protocol fields.

Priority-1 manual commands:

```powershell
python run_hcr.py --config configs\hcr\main_protocol\pathmnist_labelskew_hcr_l2_o4_feature_separable.yaml
python run_hcr.py --config configs\hcr\main_protocol\pathmnist_quantityskew_hcr_l2_o4_feature_separable.yaml
```
