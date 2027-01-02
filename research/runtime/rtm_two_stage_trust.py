"""Revise from the retained prediction early, then reassess after a fresh read."""

import torch

from .rtm_validated_phase_trust import ValidatedPhaseTrust


class TwoStageTrust(ValidatedPhaseTrust):
    """Time-indexed relation trust with separate early and late fallback actions."""

    @staticmethod
    def signal(common, initial, current):
        if initial.shape != current.shape or initial.shape[-1] != 2:
            raise ValueError("Mismatched reads")
        return torch.where(
            common[..., 3:4].bool(), initial * (current - initial), initial
        )

    def probabilities(self, common, initial, current):
        state, basis = self.encode(common, initial, current)
        code = basis.argmax(-1)
        phase = state.remainder(12) // 4
        t = self.trust[state, code, None]
        # The intermediate phase always uses the damped odds adjustment.
        t = torch.where(phase[..., None] == 1, 0.0, t)
        retained = torch.zeros_like(self.fallback)
        retained[0] = 1
        base = torch.where(phase[..., None] == 0, retained, self.fallback)
        return base + t * (self.logits.softmax(-1)[state, code] - base)
