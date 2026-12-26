"""A learned trust table calibrated on the magnitude of each frozen reader."""

import torch
from torch import nn

from .rtm_phase_trust import PhaseTrustGate


class TernaryPhaseTrust(PhaseTrustGate):
    """A nine-way read of weak and signed coordinates for one frozen reader."""

    state_count = 12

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
            (self.state_count, 9, 6), device=thresholds.device, dtype=thresholds.dtype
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
        idx = self.index(signal, self.thresholds[(state % 12) // 4])
        return state, torch.nn.functional.one_hot(idx, 9).to(initial.dtype)


class ConfidencePhaseTrust(TernaryPhaseTrust):
    """Split the states by whether the last observed odds reach three to one."""

    state_count = 24

    @staticmethod
    def state(common):
        strong = common[..., 5].abs() >= 0.5
        return PhaseTrustGate.state(common) + 12 * strong.long()


class ElapsedPhaseTrust(TernaryPhaseTrust):
    """The eighth input counts requests since the second reply, starting at zero."""

    state_count = 24

    @staticmethod
    def state(common):
        if common.shape[-1] != 8:
            raise ValueError("Expected seven observations and an elapsed request count")
        age = common[..., 7]
        if not (torch.isfinite(age) & (age >= 0) & (age == age.floor())).all():
            raise ValueError("Elapsed requests must be nonnegative integers")
        return PhaseTrustGate.state(common[..., :7]) + 12 * (age >= 2).long()
