"""Validation-based refinement selection for HCR-OFL."""

from __future__ import annotations

from math import isnan
from typing import Any


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return default if isnan(out) else out


def validation_selection_pass(
    pre_metrics: dict,
    post_metrics: dict,
    tau: float = 0.002,
    acc_tau: float = 0.0,
    macro_f1_tau: float | None = None,
    balanced_acc_tau: float | None = None,
    nll_epsilon: float = 0.02,
    ece_zeta: float | None = None,
    use_ece: bool = False,
) -> bool:
    """Return whether validation metrics support accepting a refinement.

    This is a validation-only selection gate. It is not evidence that the
    refinement cannot reduce test accuracy.
    """
    pre_acc = _finite(pre_metrics.get("acc", pre_metrics.get("accuracy", 0.0)))
    post_acc = _finite(post_metrics.get("acc", post_metrics.get("accuracy", 0.0)))
    pre_h = _finite(pre_metrics.get("hard_score", 0.0))
    post_h = _finite(post_metrics.get("hard_score", 0.0))
    pre_nll = _finite(pre_metrics.get("nll", float("nan")), default=float("nan"))
    post_nll = _finite(post_metrics.get("nll", float("nan")), default=float("nan"))

    hard_ok = post_h >= pre_h + float(tau)
    acc_ok = post_acc >= pre_acc - float(acc_tau)
    nll_ok = True if isnan(pre_nll) or isnan(post_nll) else post_nll <= pre_nll + float(nll_epsilon)

    macro_ok = True
    if macro_f1_tau is not None:
        pre_f1 = _finite(pre_metrics.get("macro_f1", float("nan")), default=float("nan"))
        post_f1 = _finite(post_metrics.get("macro_f1", float("nan")), default=float("nan"))
        macro_ok = True if isnan(pre_f1) or isnan(post_f1) else post_f1 >= pre_f1 - float(macro_f1_tau)

    bal_ok = True
    if balanced_acc_tau is not None:
        pre_bal = _finite(pre_metrics.get("balanced_acc", float("nan")), default=float("nan"))
        post_bal = _finite(post_metrics.get("balanced_acc", float("nan")), default=float("nan"))
        bal_ok = True if isnan(pre_bal) or isnan(post_bal) else post_bal >= pre_bal - float(balanced_acc_tau)

    ece_ok = True
    if use_ece and ece_zeta is not None and "ece" in pre_metrics and "ece" in post_metrics:
        pre_ece = _finite(pre_metrics.get("ece", float("nan")), default=float("nan"))
        post_ece = _finite(post_metrics.get("ece", float("nan")), default=float("nan"))
        if not isnan(pre_ece) and not isnan(post_ece):
            ece_ok = post_ece <= pre_ece + float(ece_zeta)

    return bool(hard_ok and acc_ok and macro_ok and bal_ok and nll_ok and ece_ok)
