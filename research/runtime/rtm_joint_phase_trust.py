"""Joint sign combinations of two internal relations for PhaseTrustGate."""

import torch

from .rtm_phase_trust import PhaseTrustGate


class JointPhaseTrust(PhaseTrustGate):
    """Interpolate between four joint sign combinations and a null signal."""

    @staticmethod
    def positive(signal):
        return (1 + torch.tanh(4 * signal)) * 0.5

    @classmethod
    def basis(cls, signal):
        if signal.shape[-1] != 2:
            raise ValueError("Expected two reader coordinates")
        a, b = cls.positive(signal).unbind(-1)
        joint = torch.stack(((1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b), -1)
        empty = (signal == 0).all(-1, keepdim=True)
        return torch.cat((empty.to(signal.dtype), torch.where(empty, 0.0, joint)), -1)


class SignPhaseTrust(JointPhaseTrust):
    """Quantize frozen signals while keeping policy logits trainable."""

    @staticmethod
    def positive(signal):
        return (1 + signal.sign()) * 0.5
