# HCR-OFL

Code for the paper:

**Strict One-Shot Federated Classification via Hybrid Communication-Object Reconstruction**

## Overview

HCR-OFL is a strict one-shot federated classification framework based on Hybrid Communication-Object Reconstruction. The method reconstructs server-side decision objects from one round of client communication rather than relying on iterative federated optimization.

The frozen main protocol uses O4 shared-covariance reconstruction. The O2--O5 hierarchy is provided as a diagnostic hierarchy for analyzing which communicated statistical objects are sufficient under different reconstruction assumptions.

简要说明：本仓库面向 HCR-OFL 论文复现整理，数据集、模型权重和实验缓存不随代码仓库发布。

## Repository structure

- `src/`: Core implementation modules for datasets, federated components, models, HCR logic, metrics, and utilities.
- `configs/`: YAML configuration files for HCR-OFL main protocols, encoder training, diagnostics, and stress tests.
- `scripts/`: Helper scripts for strict experiments, encoder preparation, and sanity checks.
- `figures/`: Figure-generation scripts and lightweight paper figures when present.
- `results/`: Lightweight frozen result summaries when present.
- `tables/`: Lightweight frozen paper tables in Markdown or LaTeX when present.
- `docs/`: Protocol notes, result schemas, and experiment reports.
- `run_hcr.py`: Main entry point for running HCR-OFL configurations.

## Installation

Create and activate a Python environment, then install the default requirements:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Use `requirements-cu126.txt` only for CUDA 12.6 environments.

## Datasets

Datasets are not included in this repository. Download MedMNIST v2 and CIFAR-10 from their official sources, then place them according to the paths expected by the selected configuration files.

## Reproducing the main HCR-OFL protocol

The frozen main HCR-OFL protocol uses:

- O4 / shared covariance
- covariance shrinkage = 0.3
- no refinement
- no residual reliability
- no weighted statistics

The repository includes main-protocol configurations under `configs/hcr/main_protocol/`. Existing helper scripts include:

- `scripts/run_strict_experiments.py`
- `scripts/run_medmnist_all.sh`
- `scripts/run_medmnist_all.bat`
- `scripts/run_pathmnist_minimal.sh`
- `scripts/run_pathmnist_minimal.bat`

For individual runs, use `run_hcr.py` with a configuration from `configs/hcr/main_protocol/`. Check the selected YAML file before running to confirm dataset paths, encoder checkpoint paths, and output locations.

Example pattern:

```bash
python run_hcr.py --config configs/hcr/main_protocol/pathmnist_labelskew_hcr_l2_o4_feature_separable.yaml
```

## Reproducing the O2--O5 diagnostic hierarchy

The O2--O5 hierarchy is diagnostic and does not replace the frozen main HCR-OFL protocol.

- O2: counts + class means
- O3: counts + means + diagonal second-order statistics
- O4: counts + means + pooled/shared covariance
- O5: counts + means + class-wise covariance

Use the relevant configurations under `configs/` and inspect `scripts/run_strict_experiments.py` for available experiment orchestration. If a diagnostic script is unclear for a target dataset, prefer checking the matching YAML files before launching experiments.

## Results and figures

Frozen result tables and figures are included only when lightweight CSV, Markdown, LaTeX, PDF, or image files are present in `results/`, `tables/`, and `figures/`. Some scripts and configurations may require local datasets, local encoder checkpoints, or non-public experiment outputs, so the presence of a table or figure should not be interpreted as a guarantee that every experiment is automatically reproducible without additional local artifacts.

## Citation

```bibtex
@software{li2026hcrofl,
  title = {Strict One-Shot Federated Classification via Hybrid Communication-Object Reconstruction},
  author = {Li, Ning and Li, Fei},
  year = {2026},
  publisher = {Zenodo},
  version = {v1.0.0},
  doi = {10.5281/zenodo.20930970},
  url = {https://doi.org/10.5281/zenodo.20930970}
}
```

## License

This repository is released under the MIT License. See `LICENSE` for details.
