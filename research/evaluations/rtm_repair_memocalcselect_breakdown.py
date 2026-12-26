"""R7837's registered split on whether the initial observation is informative."""

import numpy as np
import rtm_repair_memocalcaudit_policy as audit
import rtm_repair_memocalcselect_policy as policy
import rtm_repair_memocalctrust_policy as prior
from rtm_repair_memocalcselect_score import PINS, io, src


def subset(y, route, truth, h, p, anchor):
    # Select without looking at the ambiguity tag or the other anchor.
    which = route[:, h, p, anchor]
    older = y[:, :, h, 0, :, None]
    newer = y[:, :, p, 1, :, None]
    joint = y[:, :, p, 2 + int(h != p), :, None]
    result = np.where(
        which[:, None] == 0, older, np.where(which[:, None] == 1, newer, joint)
    )
    return 0.5 + (0.5 - truth) * result


def per_tool(y, route, estimates):
    # Pool the probabilities of each observed pair over rate conditions
    # before multiplying them by the corresponding prediction accuracy.
    fixed = prior.QUALITY >= 1 - prior.DRIFT[:, None]
    result = np.zeros((2, 64, 9, 8))
    for drift, q, prob in [
        (prior.DRIFT, prior.QUALITY, fixed[None]),
        (audit.DRIFT, audit.QUALITY, estimates),
    ]:
        for truth, h, p, anchor in np.ndindex(2, 2, 2, 2):
            earlier = 1 - drift if truth == h else drift
            fresh = q if truth == p else 1 - q
            gate = prob if anchor else 1 - prob
            # Half for each family of environments, half for each hidden version.
            mass = (gate * earlier[:, None] * fresh).mean() / 4
            result += mass * subset(y, route, truth, h, p, anchor)
    return result


def split():
    d = io.load(src.DEST, PINS[7822])
    z = io.load(src.file(7825, "policy"), PINS[7825])
    a = io.load(audit.DEST, PINS[7834])
    x = io.load(policy.DEST, PINS[7837])
    y = io.load(policy.file(7838, "score"), PINS[7838])
    scores = per_tool(z["vote"], x["route"], a["accept"][..., 0])
    np.testing.assert_allclose(
        scores.reshape(2, 16, 4, 9, 8).mean(2), y["groups"], rtol=0, atol=1e-12
    )
    same = d["runs"][:, 0, 1] == d["runs"][:, 0, 2]
    if same.sum() != 16:
        raise ValueError("Wrong split")
    return np.stack([scores[:, mask].mean(1) for mask in (same, ~same)])


if __name__ == "__main__":
    print(
        "Rows: same initial output (16), distinct initial outputs (48). Qwen then Gemma."
    )
    print(policy.NAMES)
    print(split()[:, :, 0] * 100)
