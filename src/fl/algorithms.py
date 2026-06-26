"""Optional initialization algorithms for HCR-OFL experiments.

Reptile is retained only as an optional initialization routine.  It is not the
HCR-OFL method and should be reported as part of the full-parameter one-shot
training protocol when enabled.
"""
from __future__ import annotations

import math
import random
import time
from typing import Callable, Iterable

import torch


def reptile_meta_init(
    model_fn: Callable[[], torch.nn.Module],
    clients: Iterable,
    device,
    meta_steps: int = 1000,
    meta_lr: float = 1e-3,
    inner_steps: int = 5,
    inner_lr: float = 1e-3,
    verbose: bool = True,
):
    device = torch.device(device)
    start_time = time.time()
    clients = list(clients)
    meta_model = model_fn().to(device)
    temp_model = model_fn().to(device)

    for model in [meta_model, temp_model]:
        for module in model.modules():
            if isinstance(module, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d)):
                module.track_running_stats = False

    meta_state = {k: v.detach().clone() for k, v in meta_model.state_dict().items()}
    client_iters = {i: iter(clients[i].train_loader) for i in range(len(clients))}

    for step in range(int(meta_steps)):
        scheduled_lr = 0.5 * float(meta_lr) * (1 + math.cos(math.pi * step / max(int(meta_steps), 1)))
        c_idx = random.randrange(len(clients))
        temp_model.load_state_dict(meta_state, strict=True)
        temp_model.train()
        optimizer = torch.optim.SGD(temp_model.parameters(), lr=float(inner_lr), momentum=0.9)
        for _ in range(int(inner_steps)):
            try:
                x, y = next(client_iters[c_idx])
            except StopIteration:
                client_iters[c_idx] = iter(clients[c_idx].train_loader)
                x, y = next(client_iters[c_idx])
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).view(-1).long()
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(temp_model(x), y)
            loss.backward()
            optimizer.step()
        trained_state = temp_model.state_dict()
        with torch.no_grad():
            for k, v in meta_state.items():
                if torch.is_tensor(v) and v.dtype.is_floating_point:
                    v.add_(trained_state[k].to(v.device) - v, alpha=scheduled_lr)
        if verbose and (step % 200 == 0 or step == int(meta_steps) - 1):
            print(f"[Reptile {step + 1}/{meta_steps}] lr={scheduled_lr:.6f} elapsed={time.time() - start_time:.1f}s")

    del temp_model, client_iters
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return meta_state
