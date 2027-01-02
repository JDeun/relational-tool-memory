"""Learn the reliability of a proposed cause order while retaining common evidence."""

import torch

from research.runtime.rtm_agreement_blend import AgreementTransfer


def context(shared):
    """Inputs available at the current decision. No original order or future outcomes."""
    if shared.ndim != 2 or shared.shape[1] != 43:
        raise ValueError("Expected 43 columns")
    phase = shared[:, 1:4]
    hit = shared[:, 5]
    after = shared[:, 7]
    if (
        not torch.isfinite(shared[:, :11]).all()
        or not ((phase == 0) | (phase == 1)).all()
        or not (phase.sum(1) == 1).all()
        or not ((hit == 0) | (hit == 1)).all()
        or not ((after >= 0) & (after <= 1)).all()
    ):
        raise ValueError("Invalid observation")
    return 8 * phase.argmax(1) + 4 * hit.long() + 2 * (after > 0.5), shared[:, 9]


def features(obs, z):
    key, change = obs
    if z.ndim != 2 or z.shape != (3, len(key)) or change.shape != key.shape:
        raise ValueError("Expected three forecasts per observation")
    if not ((z >= 0) & (z <= 1)).all():
        raise ValueError("Invalid probability")
    avg = z.mean(0, keepdim=True)
    return key + ((z - avg) * change > 0), avg


class OrderTrust(AgreementTransfer):
    """Return one estimate per candidate orientation. Selection is external."""

    def forward(self, obs, z):
        keys, avg = features(obs, z)
        return super().forward(keys, avg, z)
