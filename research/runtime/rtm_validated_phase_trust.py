"""Apply a validated per-state trust weight to the elapsed-time correction."""

import torch

from .rtm_ternary_phase_trust import ElapsedPhaseTrust


class ValidatedPhaseTrust(ElapsedPhaseTrust):
    """Use the fixed odds revision for the portion not assigned to the learned policy."""

    def __init__(self, thresholds, trust):
        super().__init__(thresholds)
        if (
            trust.shape != self.logits.shape[:2]
            or not torch.isfinite(trust).all()
            or not ((trust >= 0) & (trust <= 1)).all()
        ):
            raise ValueError("Expected a 24 by 9 table of trust weights in [0, 1]")
        self.register_buffer("trust", trust.detach().to(self.logits).clone())
        fallback = torch.zeros_like(self.logits[0, 0])
        fallback[self.actions.index("odds")] = 1
        self.register_buffer("fallback", fallback, persistent=False)

    def probabilities(self, common, initial, current):
        state, basis = self.encode(common, initial, current)
        code = basis.argmax(-1)
        amount = self.trust[state, code].unsqueeze(-1)
        policy = self.logits.softmax(-1)[state, code]
        return amount * policy + (1 - amount) * self.fallback
