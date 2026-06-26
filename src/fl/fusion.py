"""Generic full-parameter fusion candidates for HCR-OFL baselines.

This file intentionally contains no HCR-OFL decision logic. It only generates
fused full-parameter models that HCR-OFL diagnostics may compare against these
baselines.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

StateDict = Dict[str, torch.Tensor]

HEAD_KEYWORDS_DEFAULT = ["fc", "classifier", "linear", "head", "out", "proj"]


def is_float_tensor(x) -> bool:
    return torch.is_tensor(x) and x.dtype.is_floating_point


def normalize_weights(values, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    total = float(arr.sum())
    if total <= eps:
        return np.ones_like(arr, dtype=np.float64) / len(arr)
    return arr / (total + eps)


def uniform_weights(n: int) -> np.ndarray:
    if n <= 0:
        return np.asarray([], dtype=np.float64)
    return np.ones(int(n), dtype=np.float64) / float(n)


def infer_head_backbone_keys(state_dict: StateDict, head_keywords: Optional[List[str]] = None, fallback_last_n: int = 2) -> Tuple[List[str], List[str]]:
    head_keywords = head_keywords or HEAD_KEYWORDS_DEFAULT
    float_keys = [k for k, v in state_dict.items() if is_float_tensor(v)]
    head_keys = []
    for k in float_keys:
        low = k.lower()
        if any(word in low for word in head_keywords):
            head_keys.append(k)
    if not head_keys and float_keys:
        head_keys = float_keys[-fallback_last_n:]
    head_keys = sorted(dict.fromkeys(head_keys))
    backbone_keys = [k for k in float_keys if k not in set(head_keys)]
    return backbone_keys, head_keys


def state_delta(client_state: StateDict, reference_state: StateDict) -> StateDict:
    delta: StateDict = {}
    for k, v in reference_state.items():
        cv = client_state[k]
        if is_float_tensor(v):
            delta[k] = cv.detach().cpu().float() - v.detach().cpu().float()
    return delta


def flatten_delta(delta: StateDict, keys: Optional[List[str]] = None, device=None) -> torch.Tensor:
    vecs = []
    for k in (keys if keys is not None else sorted(delta.keys())):
        if k not in delta:
            continue
        v = delta[k]
        if is_float_tensor(v):
            out = v.reshape(-1).float()
            if device is not None:
                out = out.to(device)
            vecs.append(out)
    if not vecs:
        return torch.zeros(1, device=device)
    return torch.cat(vecs)


@torch.no_grad()
def apply_weighted_delta(reference_state: StateDict, deltas: List[StateDict], weights: Iterable[float], eta: float = 1.0, device=None) -> StateDict:
    weights_t = torch.as_tensor(list(weights), dtype=torch.float32, device=device)
    updated: StateDict = {}
    for k, ref in reference_state.items():
        if not is_float_tensor(ref):
            updated[k] = ref.detach().clone().to(device) if torch.is_tensor(ref) else ref
            continue
        total = torch.zeros_like(ref, dtype=torch.float32, device=device or ref.device)
        for i, d in enumerate(deltas):
            if k in d:
                total += weights_t[i] * d[k].to(total.device).float()
        updated[k] = ref.to(total.device).float() + float(eta) * total
    return updated


@torch.no_grad()
def param_fedavg(reference_state: StateDict, client_states: List[StateDict], metas: List[Dict[str, Any]], device=None, return_details: bool = False):
    """Sample-size weighted full-parameter averaging."""
    if not client_states:
        raise ValueError("client_states must be non-empty")
    weights = normalize_weights([m.get("num_samples", 1.0) for m in metas])
    deltas = [state_delta(cs, reference_state) for cs in client_states]
    fused = apply_weighted_delta(reference_state, deltas, weights, eta=1.0, device=device)
    details, summary = _basic_details(metas, weights, candidate="param_fedavg")
    summary["weighting"] = "sample_size"
    return (fused, details, summary) if return_details else fused


@torch.no_grad()
def baseosfl(reference_state: StateDict, client_states: List[StateDict], metas: List[Dict[str, Any]], device=None, return_details: bool = False):
    """Uniform full-parameter one-shot fusion baseline.

    HCR-OFL treats BaseOSFL here as a distinct generic full-parameter input
    candidate: all non-empty clients contribute equally. This avoids duplicating
    `param_fedavg`, which is sample-size weighted. Training recipe choices such
    as augmentation/proximal updates still belong to the runner/client.
    """
    if not client_states:
        raise ValueError("client_states must be non-empty")
    weights = uniform_weights(len(client_states))
    deltas = [state_delta(cs, reference_state) for cs in client_states]
    fused = apply_weighted_delta(reference_state, deltas, weights, eta=1.0, device=device)
    details, summary = _basic_details(metas, weights, candidate="baseosfl")
    summary["weighting"] = "uniform_clients"
    return (fused, details, summary) if return_details else fused


@torch.no_grad()
def uniform_fedavg(reference_state: StateDict, client_states: List[StateDict], metas: List[Dict[str, Any]], device=None, return_details: bool = False):
    """Alias for the uniform full-parameter baseline used by `baseosfl`."""
    fused, details, summary = baseosfl(reference_state, client_states, metas, device=device, return_details=True)
    summary["candidate"] = "uniform_fedavg"
    for d in details:
        d["candidate"] = "uniform_fedavg"
    return (fused, details, summary) if return_details else fused


@torch.no_grad()
def caa(reference_state: StateDict, client_states: List[StateDict], metas: List[Dict[str, Any]], w_sample: float = 0.3, w_direction: float = 0.7, temperature: float = 1.0, top_k_ratio: float = 0.8, eps: float = 1e-12, device=None, return_details: bool = False):
    """Cosine-adaptive full-model fusion candidate.

    This is kept as a generic legacy candidate for ablation/input generation.
    It is not the HCR-OFL method.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    deltas = [state_delta(cs, reference_state) for cs in client_states]
    if not deltas:
        raise ValueError("client_states must be non-empty")
    flat = [flatten_delta(d, device=device) for d in deltas]
    stacked = torch.stack(flat, dim=0)
    ref = stacked.mean(dim=0)
    ref_norm = ref / (torch.norm(ref) + eps)
    norms = torch.norm(stacked, dim=1)
    cos = torch.mv(stacked, ref_norm) / (norms + eps)
    num_keep = max(1, int(round(len(deltas) * float(top_k_ratio))))
    _, top_idx = torch.topk(cos, k=num_keep)
    mask = torch.full_like(cos, float("-inf"))
    mask[top_idx] = 0.0
    direction_weights = F.softmax((cos + mask) / max(float(temperature), 1e-6), dim=0)
    sample_sizes = torch.tensor([float(m.get("num_samples", 1.0)) for m in metas], dtype=torch.float32, device=device)
    sample_mask = torch.zeros_like(sample_sizes)
    sample_mask[top_idx] = 1.0
    sample_weights = sample_sizes * sample_mask
    sample_weights = sample_weights / (sample_weights.sum() + eps)
    weights = float(w_sample) * sample_weights + float(w_direction) * direction_weights
    weights = weights / (weights.sum() + eps)
    fused = apply_weighted_delta(reference_state, deltas, weights.detach().cpu().numpy(), eta=1.0, device=device)

    details = []
    selected_set = set(top_idx.detach().cpu().tolist())
    for i, meta in enumerate(metas):
        details.append({
            "candidate": "caa",
            "cid": int(meta.get("cid", i)),
            "num_samples": float(meta.get("num_samples", 0.0)),
            "fusion_weight": float(weights[i].detach().cpu().item()),
            "cosine_to_mean": float(cos[i].detach().cpu().item()),
            "selected_topk": int(i in selected_set),
        })
    summary = {
        "candidate": "caa",
        "mean_cosine": float(cos.mean().detach().cpu().item()),
        "selected_clients": int(len(top_idx)),
        "w_sample": float(w_sample),
        "w_direction": float(w_direction),
        "temperature": float(temperature),
        "top_k_ratio": float(top_k_ratio),
    }
    return (fused, details, summary) if return_details else fused


def fuse_candidate(candidate_name: str, reference_state: StateDict, client_states: List[StateDict], metas: List[Dict[str, Any]], device=None, return_details: bool = False, **kwargs):
    name = candidate_name.lower()
    if name == "param_fedavg":
        return param_fedavg(reference_state, client_states, metas, device=device, return_details=return_details)
    if name == "baseosfl":
        return baseosfl(reference_state, client_states, metas, device=device, return_details=return_details)
    if name == "uniform_fedavg":
        return uniform_fedavg(reference_state, client_states, metas, device=device, return_details=return_details)
    if name == "caa":
        return caa(reference_state, client_states, metas, device=device, return_details=return_details, **kwargs)
    raise ValueError(f"Unsupported full-parameter fusion candidate: {candidate_name}")


def _basic_details(metas: List[Dict[str, Any]], weights: np.ndarray, candidate: str):
    details = []
    for i, meta in enumerate(metas):
        details.append({
            "candidate": candidate,
            "cid": int(meta.get("cid", i)),
            "num_samples": float(meta.get("num_samples", 0.0)),
            "fusion_weight": float(weights[i]),
        })
    summary = {
        "candidate": candidate,
        "num_clients": len(metas),
        "weight_min": float(np.min(weights)) if len(weights) else float("nan"),
        "weight_max": float(np.max(weights)) if len(weights) else float("nan"),
    }
    return details, summary
