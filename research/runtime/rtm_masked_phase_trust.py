"""Restrict which revision phases receive a relation read."""

import torch

from .rtm_three_stage_trust import ThreeStageTrust


class MaskedPhaseTrust(ThreeStageTrust):
    """Bit 0 allows the first phase, bit 1 the middle phase and bit 2 a refresh."""

    def __init__(self, thresholds, *, mask):
        super().__init__(thresholds)
        if type(mask) is not int or not 0 <= mask <= 7:
            raise ValueError("Expected a three-bit phase mask")
        self.register_buffer(
            "enabled",
            torch.tensor(
                [bool(mask & (1 << k)) for k in range(3)], device=thresholds.device
            ),
        )

    def signal(self, common, initial, current):
        phase = (common[..., 2] + common[..., 3]).long()
        enabled = self.enabled[phase].unsqueeze(-1)
        return torch.where(enabled, super().signal(common, initial, current), 0.0)
