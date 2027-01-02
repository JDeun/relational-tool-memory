"""Independent bridge replay with a required historical and current error rate."""

from rtm_repair_bridge_check import check as _check
from rtm_repair_bridge_oracle import optimum as _optimum


def check(hist, raw, pair, prob, buy, metrics, percent):
    """Check the full held grid at the stated error rate using a 90% verifier."""
    return _check(hist, raw, pair, prob, buy, metrics, percent)


def optimum(percent):
    """Return the exact cost, purchase rate and error under the latent law."""
    return _optimum(percent)
