"""Eight-policy relational memory with independent source sign symmetry."""

import numpy as np
import torch
from torch import nn


def _votes(rows):
    if rows.dtype.kind not in "iu" or (rows < 0).any() or (rows > 7).any():
        raise ValueError("Expected integer offers and replies in the range 0 through 7")
    a, b, reply = np.moveaxis(rows, -1, 0)
    if ((a == b) | ((reply != a) & (reply != b))).any():
        raise ValueError("A reply must select one of two distinct offers")
    return np.where(reply == b, np.float32(1), np.float32(-1))


def make_state(history, changed, actions, observed):
    """Encode only observed records. Votes are -1 for A and +1 for B.

    The last two features are the number and signed sum of probes at each
    address, both divided by the fixed three-call budget. Repeated addresses
    accumulate, and the unqueried state needs no placeholder responses.
    """
    history, changed, actions, observed = map(
        np.asarray, (history, changed, actions, observed)
    )
    if history.shape[-3:] != (8, 2, 3):
        raise ValueError("Expected two historical records per policy")
    batch = history.shape[:-3]
    if (
        changed.shape != (*batch, 8)
        or changed.dtype.kind not in "biu"
        or (changed < 0).any()
        or (changed > 1).any()
    ):
        raise ValueError("Expected binary change flags for the same eight policies")
    if (
        actions.ndim != len(batch) + 1
        or actions.shape[:-1] != batch
        or actions.shape[-1] > 3
        or actions.dtype.kind not in "iu"
        or (actions < 0).any()
        or (actions > 7).any()
    ):
        raise ValueError("Expected up to three query indices from 0 through 7")
    if observed.shape != (*actions.shape, 3):
        raise ValueError("Each query must have one observed record")
    selected = actions[..., None] == np.arange(8)
    votes = _votes(observed)
    state = np.empty((*batch, 8, 5), dtype=np.float32)
    state[..., :2] = _votes(history)
    state[..., 2] = changed
    state[..., 3] = selected.sum(-2, dtype=np.float32) / 3
    state[..., 4] = (selected * votes[..., None]).sum(-2) / 3
    return state


class Memory(nn.Module):
    """Return one signed logit per policy, with positive scores favoring B.

    The caller controls weight initialization via the usual PyTorch seed.
    Shuffling rotates the last batch axis only. Keep other regimes outside
    that axis to avoid exchanging their messages.
    """

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU()
        )
        self.decoder = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))
        self.register_buffer(
            "_invert", torch.tensor([-1.0, -1.0, 1.0, 1.0, -1.0]), persistent=False
        )
        self.register_buffer(
            "_others", torch.ones(8, 8) - torch.eye(8), persistent=False
        )

    def forward(self, x, mode="full"):
        if x.shape[-2:] != (8, 5):
            raise ValueError("Expected input shaped (..., 8, 5)")
        if mode not in ("full", "off", "shuffled"):
            raise ValueError("Unexpected message mode")
        personal = self.encoder(torch.stack((x, x * self._invert), dim=-2))
        message = personal.mean(dim=-2)
        if mode == "off":
            aggregate = torch.zeros_like(message)
        else:
            # Exclude the receiving address directly, without subtracting its
            # rounded contribution from a sum that already includes it.
            aggregate = (self._others @ message) / 7
            if mode == "shuffled" and x.ndim > 2:
                aggregate = torch.roll(aggregate, shifts=1, dims=-3)
        shared = aggregate.unsqueeze(-2).expand_as(personal)
        scores = self.decoder(torch.cat((personal, shared), dim=-1))
        return scores[..., 0, 0] - scores[..., 1, 0]
