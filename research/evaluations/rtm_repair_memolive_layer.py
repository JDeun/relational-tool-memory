"""Read the two observations inside a single decoder pass. No cached query activations."""

from dataclasses import dataclass, replace

import numpy as np
import torch
from rtm_repair_apimemo_relation import features
from rtm_repair_memolearn_layer import RANK, Adapter, Memory, rms
from torch import nn


@dataclass(frozen=True)
class Episode:
    past: tuple[str, str] | None
    probe: tuple[str, str]
    query: tuple[str, str, str]

    def revise(self, past):
        return replace(self, past=past)

    def encode(self):
        x, a, b = self.query
        pair = (features(x, a), features(x, b))
        return (
            None if self.past is None else features(*self.past),
            features(*self.probe),
            pair,
        )


class Live(nn.Module):
    def __init__(self, weights, device):
        super().__init__()
        up = weights["write_weight"]
        enc = weights["encode_weight"]
        self.adapter = Adapter(enc.shape[1], up.shape[0])
        state = {
            k: torch.as_tensor(weights[k.replace(".", "_")])
            for k in self.adapter.state_dict()
        }
        if (
            any(
                w.dtype != torch.float32 or not torch.isfinite(w).all()
                for w in state.values()
            )
            or up.shape[1] != RANK
        ):
            raise ValueError("Invalid saved weights")
        self.adapter.load_state_dict(state, strict=True)
        self.to(device).eval().requires_grad_(False)

    def forward(self, h, episodes):
        observations = [None if e is None else e.encode() for e in episodes]
        if h.ndim != 2 or len(h) != len(observations):
            raise ValueError("One memory assignment per row required")
        updated = h.clone()
        # Only assigned rows take part. Do not read a placeholder for absent evidence.
        for has_past in (False, True):
            idx = [
                i
                for i, ob in enumerate(observations)
                if ob is not None and (ob[0] is not None) == has_past
            ]
            if not idx:
                continue

            def column(k, idx=idx):
                return torch.as_tensor(
                    np.asarray([observations[i][k] for i in idx]),
                    dtype=h.dtype,
                    device=h.device,
                )

            bank = Memory(column(0) if has_past else None, column(1))
            key = bank.read(column(2))
            token = h[idx]
            updated[idx] = token + rms(token) * self.adapter(key, token)
        return updated

    @torch.no_grad()
    def run(self, net, x, episodes):
        if net.training or x.ndim != 2 or len(episodes) != len(x) or not len(x):
            raise ValueError("Expected frozen model and aligned episodes")
        block = net.model.language_model.layers[-1]
        allowed = {x.shape[1]}
        if hasattr(block, "pre_feedforward_layernorm"):
            allowed.add(1)
        moved = None

        def write(module, args):
            nonlocal moved
            h = args[0]
            if (
                moved is not None
                or h.ndim != 3
                or len(h) != len(x)
                or h.shape[1] not in allowed
            ):
                raise ValueError("Repeated or malformed final MLP")
            new = h.clone()
            new[:, -1] = self(h[:, -1], episodes)
            moved = (new[:, -1] - h[:, -1]).norm(dim=-1)
            return (new, *args[1:])

        with block.mlp.register_forward_pre_hook(write):
            out = net(input_ids=x, use_cache=False, logits_to_keep=1)
        if moved is None:
            raise ValueError("Missing memory access")
        return out.logits[:, -1].float(), moved
