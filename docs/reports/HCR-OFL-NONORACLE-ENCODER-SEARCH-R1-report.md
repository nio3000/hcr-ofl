# HCR-OFL-NONORACLE-ENCODER-SEARCH-R1 Report

## Stage Goal

Search for a non-oracle frozen shared encoder that can support the fixed HCR-O4-L2 mainline.

## Fixed Mainline

All available encoders use L2-normalized O4/LDA, covariance shrinkage 0.3, prior temperature 1.0, disabled refinement, and disabled residual reliability weighting.

## Oracle Context

Oracle encoder HCR-O4-L2 previously reached 0.905153 mean accuracy. This stage does not use the oracle encoder as a candidate.

## Encoder Summary

| encoder | status | mean HCR acc | linear probe | NCM | raw O4 | L2 O4 | recommendation |
|---|---|---:|---:|---:|---:|---:|---|
| feature_separable_resnet18 | available | 0.904318 | 0.900696 | 0.893872 | 0.893872 | 0.904318 | candidate_main_protocol_encoder |
| feature_separable_meta_init | planned_not_available | nan | nan | nan | nan | nan | planned_not_available |
| imagenet_resnet18 | available | 0.717270 | 0.799164 | 0.688858 | 0.705571 | 0.717270 | insufficient_frozen_feature_quality |
| reptile_meta_init | available | 0.530780 | 0.587744 | 0.335655 | 0.387465 | 0.530919 | insufficient_frozen_feature_quality |

## Seed Results

| encoder | seed | HCR acc | macro F1 | balanced acc | AUC | condition |
|---|---:|---:|---:|---:|---:|---:|
| feature_separable_resnet18 | 42 | 0.904318 | 0.870594 | 0.872656 | 0.948873 | 1.163103 |
| feature_separable_resnet18 | 52 | 0.904318 | 0.870594 | 0.872656 | 0.948873 | 1.163103 |
| feature_separable_resnet18 | 62 | 0.904318 | 0.870594 | 0.872656 | 0.948873 | 1.163103 |
| imagenet_resnet18 | 42 | 0.717270 | 0.673376 | 0.688758 | 0.942517 | 5.816294 |
| imagenet_resnet18 | 52 | 0.717270 | 0.673376 | 0.688758 | 0.942517 | 5.816294 |
| imagenet_resnet18 | 62 | 0.717270 | 0.673376 | 0.688758 | 0.942517 | 5.816294 |
| reptile_meta_init | 42 | 0.530780 | 0.361564 | 0.421540 | 0.871865 | 1.034970 |
| reptile_meta_init | 52 | 0.530780 | 0.361564 | 0.421540 | 0.871864 | 1.034970 |
| reptile_meta_init | 62 | 0.530780 | 0.361564 | 0.421540 | 0.871864 | 1.034970 |

## Required Questions

- ImageNet pretrained ResNet18 is not sufficient as the formal shared encoder in this run: mean HCR accuracy is 0.717270, below the 0.85 candidate threshold.
- Reptile meta-init fails again as a frozen encoder: mean HCR accuracy is 0.530780, matching the expected weak frozen-feature control behavior.
- L2-O4 improves over raw O4 by +0.011699 for ImageNet and +0.143454 for Reptile.
- Frozen linear probe exceeds HCR-O4-L2 by +0.081894 for ImageNet and +0.056964 for Reptile.
- The between/within ratio alone does not explain performance: Reptile has a high ratio because intra-class variance is tiny, but class-center distances are also tiny and HCR accuracy remains low.
- A formal non-oracle main-protocol encoder was found in this stage.
- Feature-separable meta-init status is planned_not_available; the next useful step is to train a frozen-feature-separable encoder instead of optimizing for fast adaptation.

## Legacy Residue Check

New CSVs and this report were generated with HCR-only fields and checked for forbidden legacy markers.

## Artifacts

- outputs/hcr_nonoracle_encoder_search.csv
- outputs/hcr_nonoracle_encoder_summary.csv
