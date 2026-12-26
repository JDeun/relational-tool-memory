"""R8844. Compare intermittent and continuous monitoring on the same streams."""

import numpy as np
import rtm_repair_memodaycadence_data as data
import rtm_repair_memodaystopflip_policy as prior


class Cadence:
    """Keep a separate earliest eligible batch for each panel and stream."""

    def __init__(self):
        self.ready = np.zeros((2, 64), dtype=np.int64)

    def __call__(self, t, active, signal):
        if t:
            # A disagreement at t-1 blocks t and t+1. A missing anchor or
            # match at t-1 imposes no new delay.
            self.ready[signal[..., t - 1] == 0] = t + 2
        self.ready[~active] = t
        return active & (self.ready <= t)


def stream(public, events):
    """Gate scheduled anchors only, leaving the three-batch vote rule unchanged."""
    return prior.stream(public, events, select_monitor=Cadence())


def report():
    public = data.read(8843)
    with data.channel() as events:
        logs = stream(public, events)
    with data.channel() as events:
        continuous = prior.stream(public, events)
    for key in ("calls", "seen", "choice"):
        np.testing.assert_array_equal(logs[key][:, :2], continuous[key][:, :2])
    return {
        "run": 8844,
        "registration": data.REG,
        "sources": [data.PINS[8843]],
        "arms": data.ARMS,
        "layout": (
            "R8839 axes. Unprefixed arrays use intermittent monitoring. "
            "Continuous arrays replay all four original arms on a separate channel. "
            "Signal -1 includes skipped batches even if ordinary calls found stable reports."
        ),
    }, {
        **logs,
        **{"continuous" + key.capitalize(): value for key, value in continuous.items()},
    }


if __name__ == "__main__":
    data.io.save(data.file(8844, "policy"), *report())
