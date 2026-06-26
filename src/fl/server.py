"""Minimal full-parameter server wrapper for HCR-OFL experiments."""

from __future__ import annotations

import torch

from src.hcr.metrics import evaluate_model


class FLServer:
    def __init__(self, model_fn, device):
        self.device = torch.device(device)
        self.model_fn = model_fn
        self.global_model = model_fn().to(self.device)

    def get_state(self):
        return {k: v.detach().clone() for k, v in self.global_model.state_dict().items()}

    def set_state(self, state):
        new_state = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in state.items()}
        self.global_model.load_state_dict(new_state, strict=True)

    @torch.no_grad()
    def test(self, dataset, batch_size: int = 256, num_classes=None):
        self.global_model.eval()
        return evaluate_model(self.global_model, dataset, device=self.device, batch_size=batch_size, num_classes=num_classes)

    def save_model(self, path: str):
        torch.save(self.global_model.state_dict(), path)
