"""Use the first read until a refresh and condition revisions on both reads thereafter."""

from .rtm_ternary_phase_trust import ElapsedPhaseTrust
from .rtm_two_stage_trust import TwoStageTrust


class ThreeStageTrust(ElapsedPhaseTrust):
    """Learn all three phases with a common distribution over six actions."""

    signal = staticmethod(TwoStageTrust.signal)
