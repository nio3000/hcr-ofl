"""Non-IID data partitions for HCR-OFL.

Only generic partition utilities are provided. Communication-object
reconstruction logic is implemented separately.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def dirichlet_label_partition(labels, num_clients: int, alpha: float, seed: int = 42, return_stats: bool = True, verbose: bool = False):
    """Label-skew Dirichlet partition.

    Returns a list of numpy index arrays, one per client. The implementation is
    robust to small classes and empty clients; empty clients are allowed but
    reported in stats so the runner can decide whether to resample.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels).reshape(-1)
    if len(labels) == 0:
        raise ValueError("labels must be non-empty")
    num_classes = int(labels.max() + 1)
    client_indices: List[list] = [[] for _ in range(num_clients)]
    client_class_counts = np.zeros((num_clients, num_classes), dtype=int)

    for c in range(num_classes):
        class_idx = np.where(labels == c)[0]
        rng.shuffle(class_idx)
        if len(class_idx) == 0:
            continue
        proportions = rng.dirichlet(float(alpha) * np.ones(num_clients))
        proportions = proportions / proportions.sum()
        split_points = (np.cumsum(proportions) * len(class_idx)).astype(int)[:-1]
        shards = np.split(class_idx, split_points)
        for cid, shard in enumerate(shards):
            if len(shard) > 0:
                client_indices[cid].extend(shard.tolist())
                client_class_counts[cid, c] += int(len(shard))

    out = []
    for cid in range(num_clients):
        arr = np.asarray(client_indices[cid], dtype=int)
        rng.shuffle(arr)
        out.append(arr)

    stats = _compute_partition_stats(out, labels, client_class_counts) if return_stats else None
    if verbose and stats is not None:
        _print_partition_summary(stats, alpha, "label")
    return (out, stats) if return_stats else out


def quantity_skew_partition(labels, num_clients: int, alpha_q: float, seed: int = 42, return_stats: bool = True, verbose: bool = False):
    """Quantity-skew Dirichlet partition."""
    rng = np.random.default_rng(seed)
    labels_arr = np.asarray(labels).reshape(-1)
    total = len(labels_arr)
    if total == 0:
        raise ValueError("labels must be non-empty")
    props = rng.dirichlet(float(alpha_q) * np.ones(num_clients))
    sizes = np.floor(props * total).astype(int)
    remainder = total - int(sizes.sum())
    if remainder > 0:
        for cid in rng.choice(num_clients, size=remainder, replace=True):
            sizes[cid] += 1
    elif remainder < 0:
        for cid in rng.choice(np.where(sizes > 0)[0], size=-remainder, replace=True):
            sizes[cid] -= 1

    indices = np.arange(total)
    rng.shuffle(indices)
    client_indices = []
    start = 0
    for size in sizes:
        client_indices.append(indices[start:start + int(size)])
        start += int(size)

    num_classes = int(labels_arr.max() + 1)
    client_class_counts = np.zeros((num_clients, num_classes), dtype=int)
    for cid, idx in enumerate(client_indices):
        if len(idx) == 0:
            continue
        unique, counts = np.unique(labels_arr[idx], return_counts=True)
        client_class_counts[cid, unique] = counts

    stats = _compute_partition_stats(client_indices, labels_arr, client_class_counts) if return_stats else None
    if verbose and stats is not None:
        _print_partition_summary(stats, alpha_q, "quantity")
    return (client_indices, stats) if return_stats else client_indices


def make_partition(labels, split_type: str, num_clients: int, alpha: float, seed: int = 42, return_stats: bool = True, verbose: bool = False):
    split_type = split_type.lower()
    if split_type in {"label", "label_skew", "dirichlet_label"}:
        return dirichlet_label_partition(labels, num_clients, alpha, seed=seed, return_stats=return_stats, verbose=verbose)
    if split_type in {"quantity", "quantity_skew", "dirichlet_quantity"}:
        return quantity_skew_partition(labels, num_clients, alpha, seed=seed, return_stats=return_stats, verbose=verbose)
    raise ValueError(f"Unsupported split_type: {split_type}")


def _compute_partition_stats(client_indices, labels, client_class_counts):
    labels = np.asarray(labels).reshape(-1)
    samples = [int(len(idx)) for idx in client_indices]
    positive = [x for x in samples if x > 0]
    imbalance = float(max(positive) / min(positive)) if positive else float("nan")
    stats = {
        "num_clients": int(len(client_indices)),
        "total_samples": int(sum(samples)),
        "original_samples": int(len(labels)),
        "empty_clients": int(sum(x == 0 for x in samples)),
        "samples_per_client": samples,
        "client_class_counts": client_class_counts.astype(int).tolist(),
        "class_coverage_per_client": np.sum(client_class_counts > 0, axis=1).astype(int).tolist(),
        "client_coverage_per_class": np.sum(client_class_counts > 0, axis=0).astype(int).tolist(),
        "imbalance_ratio": imbalance,
        "entropy_per_client": [],
    }
    for row in client_class_counts:
        total = row.sum()
        if total <= 0:
            stats["entropy_per_client"].append(0.0)
            continue
        probs = row[row > 0] / total
        stats["entropy_per_client"].append(float(-np.sum(probs * np.log(probs + 1e-12))))
    return stats


def _print_partition_summary(stats, alpha, skew_type: str):
    samples = stats["samples_per_client"]
    print("\n" + "=" * 50)
    print(f"Partition summary type={skew_type}, alpha={alpha}")
    print("=" * 50)
    print(f"clients={stats['num_clients']} total={stats['total_samples']} / {stats['original_samples']} empty={stats['empty_clients']}")
    if samples:
        print(f"samples/client mean={np.mean(samples):.1f} min={min(samples)} max={max(samples)} imbalance={stats['imbalance_ratio']:.2f}")
    print(f"class coverage/client mean={np.mean(stats['class_coverage_per_client']):.2f}")
    print(f"entropy/client mean={np.mean(stats['entropy_per_client']):.3f}")
    print("=" * 50 + "\n")
