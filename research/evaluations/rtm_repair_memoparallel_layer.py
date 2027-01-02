"""Reliability-aware routing with matched writes before and after the frozen MLP."""

import math

import rtm_repair_memopick_layer as prior
import torch
from torch import nn
from torch.nn import functional as F

LIMIT = prior.LIMIT
PATHS = ("internal", "external", "constant", "direct", "static")


class Reader(nn.Module):
    def __init__(self, width, mode):
        super().__init__()
        if mode not in PATHS:
            raise ValueError("Unknown readout")
        self.mode = mode
        # Draw the original gate and head first to preserve seeded comparisons.
        self.base = prior.Reader(width, "direct" if mode == "direct" else "internal")
        if mode != "static":
            self.raw = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        if mode not in ("direct", "static"):
            self.hidden = nn.Linear(width, 8, bias=False)
            self.correction = nn.Linear(8, 3, bias=False)
            nn.init.zeros_(self.correction.weight)

    def forward(self, tail, rec, key, trust):
        """Route past, recent and joint evidence. Trust contains two error rates."""
        if (
            not isinstance(trust, torch.Tensor)
            or trust.shape != (len(key), 2)
            or not trust.is_floating_point()
            or not ((trust >= 0) & (trust <= 1)).all()
        ):
            raise ValueError("Expected two error rates in [0, 1] per example")
        if self.mode == "static":
            return self.base(tail, rec, key)

        logits = self.base.weights(prior.features(key))
        error = trust.to(key)
        # Keep endpoints finite before the tighter log-odds clip.
        odds = (-torch.logit(error, eps=0.001)).clamp(-4, 4)
        centered = odds - odds.mean(-1, keepdim=True)
        logits = logits + F.softplus(self.raw) * F.pad(centered, (0, 1))
        if self.mode != "direct":
            h = rec["h"]
            state = torch.ones_like(h) if self.mode == "constant" else h
            hidden = torch.tanh(self.hidden(state / prior.legacy.rms(state)))
            gap = (error[:, :1] - error[:, 1:]).abs()
            logits = logits + gap * self.correction(
                hidden - hidden.mean(-1, keepdim=True)
            )

        weights = logits.softmax(-1)
        mixed = (weights[:, :, None] * key).sum(1) / 32
        if self.mode == "direct":
            return self.base.head(mixed), None, weights

        relative = LIMIT * torch.tanh(self.base.head(mixed, state) / LIMIT)
        if self.mode == "external":
            final = tail.replay(h, rec["skip"], rec["aux"])
            step = prior.legacy.rms(final) * relative
            final = final + step
        else:
            step = prior.legacy.rms(h) * relative
            final = tail.replay(h + step, rec["skip"], rec["aux"])
        return tail.project(final), step, weights
