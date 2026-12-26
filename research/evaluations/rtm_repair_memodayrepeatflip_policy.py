"""R8849. Compare intermittent and continuous monitoring on the same streams."""

import numpy as np
import rtm_repair_memodayrepeatflip_data as data
import rtm_repair_memodaystopflip_policy as prior
from rtm_repair_memodaycadence_policy import stream


def report():
    public = data.read(8848)
    with data.channel() as events:
        logs = stream(public, events)
    with data.channel() as events:
        continuous = prior.stream(public, events)
    for key in ("calls", "seen", "choice"):
        np.testing.assert_array_equal(logs[key][:, :2], continuous[key][:, :2])
    return {
        "run": 8849,
        "registration": data.REG,
        "sources": [data.PINS[8848]],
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
    data.io.save(data.file(8849, "policy"), *report())
