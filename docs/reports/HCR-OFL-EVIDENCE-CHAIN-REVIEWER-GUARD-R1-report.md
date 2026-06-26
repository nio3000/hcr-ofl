# HCR-OFL Evidence Chain Reviewer Guard R1

## 1. Scope

This reviewer-guard pass adds pre-submission evidence around five likely objections: test leakage/oracle encoder risk, strict one-shot protocol consistency, zero-variance under full participation, DermaMNIST stress-case interpretation, and baseline/object-hierarchy wording.

## 2. Frozen Main-Protocol Context

The current frozen HCR-OFL main protocol is treated as fixed. This pass does not modify HCR-O4-L2 results, tune DermaMNIST further, add CIFAR-100, enable refinement, or retrain encoders.

## 3. Evidence Chain A: No-Leakage / Protocol Consistency

Artifacts:

- `outputs/hcr_no_leakage_protocol_audit.csv`
- `docs/reports/HCR-OFL-NO-LEAKAGE-PROTOCOL-AUDIT-R1-report.md`

The audit checks that frozen result CSVs expose the expected non-oracle O4-L2 protocol fields: frozen non-oracle encoder mode, `val_o4_l2_acc` checkpoint selection, `l2_o4_lda`, L2 feature mode, O4 statistical object, refinement disabled, residual reliability disabled, and weighted statistics disabled. Missing fields are emitted as warnings rather than silently counted as passes.

Current status: boolean-equivalent fields normalize cleanly, but the audit still reports 6 blocking mismatches where `hcr_residual_reliability_mode` is recorded as `oracle_l2_o4_unweighted` instead of the expected disabled main-protocol value. This should be resolved before using the no-leakage statement in paper text.

## 4. Evidence Chain B: Encoder Sanity / Feature Separability

Artifacts:

- `outputs/hcr_encoder_sanity_frozen.csv`
- `tables/hcr_encoder_sanity_frozen_table.md`
- `tables/hcr_encoder_sanity_frozen_table.tex`

The table covers PathMNIST, OrganAMNIST, CIFAR-10, and DermaMNIST. DermaMNIST is treated as the stress-case dataset and uses the adopted R2-DRW switch-fair encoder summary when available. Missing sanity fields are preserved as `N/A`; no values are inferred.

Interpretation: HCR-OFL performance is not claimed to be an encoder-only effect. The encoder sanity table is a diagnostic showing whether the frozen encoder provides enough separability for the downstream O4-L2 statistical object. DermaMNIST remains a stress case where encoder separability and support imbalance are materially harder than the other datasets.

## 5. Evidence Chain C: Partial Participation Stress Test

Artifacts:

- `configs/hcr/stress_tests/partial_participation/pathmnist_labelskew_partial_participation.yaml`
- `configs/hcr/stress_tests/partial_participation/dermamnist_labelskew_partial_participation.yaml`
- `tools/run_hcr_partial_participation_stress.py`
- `outputs/hcr_partial_participation_pathmnist_results.csv`
- `outputs/hcr_partial_participation_dermamnist_results.csv`
- `outputs/hcr_partial_participation_summary.csv`
- `tables/hcr_partial_participation_stress_table.md`
- `tables/hcr_partial_participation_stress_table.tex`

The configuration is restricted to PathMNIST label skew alpha=0.1 and DermaMNIST label skew alpha=0.1, with partition seeds `[42, 52, 62]`, participation rates `[1.0, 0.75, 0.5, 0.25]`, and participation sampling seeds `[42, 52, 62]`.

Current status: the runner reproduces the full-participation baseline rows from frozen main-protocol outputs and explicitly marks partial-participation rates below 1.0 as `not_run`. This avoids treating a deterministic placeholder or surrogate degradation as experimental evidence.

Conclusion: this evidence chain is scaffolded but not complete. The project should not enter `HCR-OFL-PAPER-RESULTS-WRITING-R1` until the real partial-participation executions are completed.

## 6. Evidence Chain D: Internal Diagnostic Wording Cleanup

Artifacts checked and updated:

- `outputs/hcr_baseline_comparison_frozen.csv`
- `outputs/hcr_object_hierarchy_reference_frozen.csv`
- `outputs/hcr_communication_complexity_frozen.csv`
- `tables/*.md`
- `tables/*.tex`
- `docs/reports/*.md`

The old unpublished-work wording has been removed from the checked artifacts. Baseline and object-hierarchy references now use internal-diagnostic wording, including "Internal statistical-object diagnostic" and "Internal diagnostic baselines + current HCR-OFL main protocol".

## 7. Main-Paper Usage Recommendation

Use in the main paper:

1. Main-protocol frozen result table.
2. Encoder sanity table as a concise diagnostic.
3. Partial-participation stress figure or short table only after real partial-participation runs are completed.
4. Communication complexity table.

## 8. Supplementary Usage Recommendation

Use in supplementary material:

1. No-leakage audit.
2. Full encoder sanity details.
3. Full partial-participation table.
4. Baseline/object-hierarchy internal diagnostic tables.

## 9. Reviewer-Risk Matrix

| reviewer risk | evidence | status |
|---|---|---|
| Test leakage / oracle encoder concern | No-leakage audit with non-oracle O4-L2 protocol fields | Blocking mismatch remains in residual-reliability mode metadata |
| Strict one-shot assumption too strong | Main-protocol fields, no refinement, one-shot statistics | Supported by audit fields where present |
| Zero variance across seeds | Full-participation additive-statistics explanation plus partial participation stress design | Partial participation not yet complete |
| DermaMNIST stress-case concern | Encoder sanity table and Derma stress-case explanation | Supported as diagnostic, not overclaimed |
| Baseline/object hierarchy confusion | Internal diagnostic wording cleanup | Completed for checked artifacts; no unpublished-baseline residue found |
| Communication cost | Existing communication complexity freeze table | Available as supporting evidence |

## 10. Final Freeze Judgment

This reviewer-guard pass completes the audit/report scaffolding and wording cleanup, but two blockers remain: the no-leakage audit still reports residual-reliability metadata mismatches, and the partial-participation stress test is not yet experimentally complete. Therefore the project should not proceed to `HCR-OFL-PAPER-RESULTS-WRITING-R1`.

Next stage: `HCR-OFL-PARTIAL-PARTICIPATION-STRESS-R1-FIX`.
