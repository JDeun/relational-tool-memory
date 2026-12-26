"""R6543. Verify every projected action from library point outcomes."""

import numpy as np
import rtm_repair_drift_score as score
from test_repair_drift_reward import reference

io = score.io
PINS = score.PINS
DEST = score.data.file(6543, "verify")


def report():
    y = io.load(score.DEST, PINS[6540])
    z = io.load(score.stream.DEST, PINS[6535])
    a = io.load(score.data.DEST, PINS[6532])
    u = io.load(score.policy.DEST, PINS[6539])
    src = score.stream.mass
    mass = io.load(src.DEST, PINS[6441])
    tools = io.load(src.previous.score.prior.DEST, PINS[6402])
    topic = np.zeros(48, int)
    topic[y["pairs"][:, 1]] = 1
    np.testing.assert_array_equal(topic, y["topic"])
    choice = u["choice"]
    merge = choice.reshape(*choice.shape[:2], -1, *choice.shape[4:])
    expected = reference(
        merge,
        z["ticket"],
        topic,
        a["family"],
        tools["point"],
        mass["cases"],
        z["clean"],
    )
    error = abs(expected.reshape(y["path"].shape) - y["path"])
    np.testing.assert_allclose(error, 0, rtol=0, atol=1e-12)
    return {
        "run": 6543,
        "registration": score.data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[i] for i in (6402, 6441, 6532, 6535, 6539, 6540)],
        "layout": "Absolute deviation of each path estimate from an independent weighted sum of the two possible directions and actual tool outputs.",
    }, {"error": error}


if __name__ == "__main__":
    io.save(DEST, *report())
