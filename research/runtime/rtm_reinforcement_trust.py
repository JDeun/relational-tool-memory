"""Trust a revision only after a second relation read is available."""

import torch

from .rtm_validated_phase_trust import ValidatedPhaseTrust


class ReinforcementTrust(ValidatedPhaseTrust):
    """Use how the second read strengthens or weakens each original coordinate."""

    @staticmethod
    def signal(common, initial, current):
        if initial.shape != current.shape or initial.shape[-1] != 2:
            raise ValueError("Mismatched reads")
        product = initial * (current - initial)
        return torch.where(common[..., 3:4].bool(), product, torch.zeros_like(product))

    def probabilities(self, common, initial, current):
        result = super().probabilities(common, initial, current)
        # Even a loaded checkpoint with nonzero early weights must wait for a reread.
        return torch.where(common[..., 3:4].bool(), result, self.fallback)
