"""Equal-weight fusion of two independently parameterized trust branches."""

from torch import nn

from .rtm_phase_trust import PhaseTrustGate


class PairedPhaseTrust(nn.Module):
    """Keep a direct path active while measuring the incremental second path."""

    def __init__(self):
        super().__init__()
        self.direct = PhaseTrustGate()
        self.second = PhaseTrustGate()

    def probabilities(self, common, direct, second):
        a = self.direct.probabilities(common, *direct)
        b = self.second.probabilities(common, *second)
        return (a + b) * 0.5

    def forward(self, common, direct, second, retained, alternatives):
        """Each read pair holds initial and current values from the same history."""
        if (
            alternatives.shape != (*common.shape[:-1], 5)
            or retained.shape != common.shape[:-1]
        ):
            raise ValueError(
                "Expected one retained and five alternative forecasts per input"
            )
        prob = self.probabilities(common, direct, second)
        return retained + ((alternatives - retained[..., None]) * prob[..., 1:]).sum(-1)
