"""A learned trust table calibrated on the magnitude of each frozen reader."""

import torch
from torch import nn

from .rtm_phase_trust import PhaseTrustGate


class TernaryPhaseTrust(PhaseTrustGate):
    """A nine-way read of weak and signed coordinates for one frozen reader."""

    def __init__(self, thresholds):
        nn.Module.__init__(self)
        if (
            thresholds.shape != (3, 2)
            or not torch.isfinite(thresholds).all()
            or (thresholds < 0).any()
        ):
            raise ValueError("Expected three pairs of nonnegative thresholds")
        self.register_buffer("thresholds", thresholds.detach().clone())
        logits = torch.zeros(
            (12, 9, 6), device=thresholds.device, dtype=thresholds.dtype
        )
        logits[..., 5] = 3.0
        self.logits = nn.Parameter(logits)

    @staticmethod
    def signal(common, initial, current):
        if initial.shape != current.shape or initial.shape[-1] != 2:
            raise ValueError("Mismatched reads")
        return torch.where(common[..., 3:4].bool(), current - initial, initial)

    @staticmethod
    def index(signal, cutoff):
        digits = (signal > cutoff).long() - (signal < -cutoff).long() + 1
        return 3 * digits[..., 0] + digits[..., 1]

    def encode(self, common, initial, current):
        if common.shape[:-1] != initial.shape[:-1]:
            raise ValueError("Mismatched observation batch")
        state = self.state(common)
        signal = self.signal(common, initial, current)
        idx = self.index(signal, self.thresholds[state // 4])
        return state, torch.nn.functional.one_hot(idx, 9).to(initial.dtype)
