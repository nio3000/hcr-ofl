"""Optional Reptile meta-initialization utility for full-parameter one-shot baselines.

This remains a baseline-training component, not the HCR-OFL method itself.
"""

from __future__ import annotations

import math
import random
import time

import torch


def reptile_meta_init(model_fn, clients, device, meta_steps: int = 1000, meta_lr: float = 1e-3, inner_steps: int = 5, inner_lr: float = 1e-3, verbose: bool = True):
    device = torch.device(device)
    start = time.time()
    meta_model = model_fn().to(device)
    temp_model = model_fn().to(device)

    for model in (meta_model, temp_model):
        for module in model.modules():
            if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                module.track_running_stats = False

    meta_state = {k: v.detach().clone() for k, v in meta_model.state_dict().items()}
    client_indices = list(range(len(clients)))
    client_iters = {i: iter(clients[i].train_loader) for i in client_indices}

    for step in range(int(meta_steps)):
        scheduled_lr = 0.5 * float(meta_lr) * (1.0 + math.cos(math.pi * step / max(int(meta_steps), 1)))
        cid = random.choice(client_indices)
        temp_model.load_state_dict(meta_state, strict=True)
        temp_model.train()
        optimizer = torch.optim.SGD(temp_model.parameters(), lr=float(inner_lr), momentum=0.9)
        for _ in range(int(inner_steps)):
            try:
                x, y = next(client_iters[cid])
            except StopIteration:
                client_iters[cid] = iter(clients[cid].train_loader)
                x, y = next(client_iters[cid])
            x = x.to(device, non_blocking=True)
            y = torch.as_tensor(y, dtype=torch.long, device=device).reshape(-1)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(temp_model(x), y)
            loss.backward()
            optimizer.step()
        trained_state = temp_model.state_dict()
        with torch.no_grad():
            for k, v in meta_state.items():
                if torch.is_tensor(v) and v.dtype.is_floating_point:
                    v.add_(trained_state[k].detach() - v, alpha=scheduled_lr)
        if verbose and (step % 200 == 0 or step == int(meta_steps) - 1):
            print(f"[{step + 1:4d}/{meta_steps}] meta_lr={scheduled_lr:.6f} elapsed={time.time() - start:.1f}s")

    del temp_model, client_iters
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {k: v.detach().cpu().clone() for k, v in meta_state.items()}
