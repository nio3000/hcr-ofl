# HCR-OFL-EXPERIMENT-COMPLETION-R1 Report

Generated: 2026-06-24 08:10:26

## Artifact Directory

- Completion root: `outputs/hcr_ofl_r1_complete`
- Figures: `outputs/hcr_ofl_r1_complete/figures`
- Logs: `outputs/hcr_ofl_r1_complete/logs`

## Evidence Summary

- Frozen main-protocol rows: 5.
- Baseline comparison rows: 5; minimum HCR gain over best reference baseline: 2.73 percentage points.
- Client-participation robustness rows: 8.
- Requested alpha-grid rows absent from frozen artifacts: 12.
- Oracle alignment max test-logit difference: 0.000976562.
- Diagnostic refinement degradation rows: 1.

## Generated Files

- `main_results.csv`
- `baseline_comparison.csv`
- `ablation_oobject.csv`
- `robustness_iid.csv`
- `robustness_clients.csv`
- `communication_cost.csv`
- `oracle_alignment.csv`
- `refinement_reliability_audit.csv`
- `logs/experiment_log.txt`
- `logs/error_log.txt`
- `figures/fig_main_results.png`
- `figures/fig_ablation_o4.png`
- `figures/fig_robustness.png`
- `figures/fig_comm_efficiency.png`
- `figures/fig_fedavg_vs_hcr.png`

## Scope Notes

No new training or main-protocol experiment was launched by this assembler. It packages frozen evidence and flags missing requested evidence explicitly.
The current workspace contains alpha=0.1 main-protocol evidence for PathMNIST, OrganAMNIST, CIFAR-10, and DermaMNIST. It does not contain completed alpha=0.3, 0.5, and 1.0 rows for all four datasets.
The main protocol keeps refinement disabled; diagnostic oracle-alignment refinement rows are reported separately.

## Final Decision

B. O4 hypothesis partially supported -> requires head refinement

The frozen alpha=0.1 evidence is strong, but the requested alpha grid is incomplete in this workspace.
