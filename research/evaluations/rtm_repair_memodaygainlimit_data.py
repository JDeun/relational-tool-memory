"""R9260. Previously observed endpoint scores for a retrospective gain bound."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaycenterwrite_data as center
from rtm_prefix_locks import PINS

REG = "48584d58b0e5df87ecfbdb60bd76831b7475b64d"
ARMS = ("alone", "concat", "post")
NAMES = ("data", "score", "verify")
PANELS = (9227, 9239, 9253)


def file(n, label):
    if n not in range(9260, 9263) or label != NAMES[n - 9260]:
        raise ValueError("Invalid gain bound stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaygainlimit-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9260]), PINS[n])


def report():
    values, truth = [], []
    for panel, n in zip((center.prev.gate, center.prev, center), PANELS, strict=True):
        policy = panel.read(n)
        labels = panel.pairing()[1]
        signs = policy["direction"][0]
        np.testing.assert_array_equal(signs[0], -signs[1])
        values.append(policy["scores"][0, [panel.ARMS.index(k) for k in ARMS]])
        truth.append(np.where(signs[..., None] > 0, labels[..., 0], labels[..., 1]))
    return {
        "run": 9260,
        "registration": REG,
        "sources": [PINS[n] for n in (9223, 9227, 9237, 9239, 9251, 9253)],
        "arms": ARMS,
        "panels": PANELS,
        "layout": "Existing clean unamplified scores and fixed targets for each pair. Retrospective mathematical analysis, not new validation.",
    }, {"values": np.stack(values), "truth": np.stack(truth).astype(np.int8)}


if __name__ == "__main__":
    io.save(file(9260, "data"), *report())
