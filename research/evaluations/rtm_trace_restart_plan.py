"""R6056. Replay unchanged decision functions on the last eight groups of both futures."""

import json

import numpy as np
import rtm_trace_restart_feed as feed
import rtm_trace_retire_plan as prev

PINS = feed.PINS
io = feed.io
DEST = feed.data.data.file(6056, "restart-plan")
ARMS = (
    "joint",
    "relation",
    "external",
    "original",
    "static",
    "discount",
    "switch",
    "always",
    "never",
)


def one(i, old, new):
    name = feed.MODELS[i]
    path = feed.data.data.file(6054 + i, "restart-" + name)
    m = json.loads(path.read_text())
    x = io.load(path, PINS[6054 + i])
    if not (
        m["revision"] == json.loads(feed.DEST.read_text())["revisions"][i]
        and m["registration"] == feed.REG
        and m["source"] == PINS[6053]
        and m["ordinary"] == [6, 0]
        and m["offGap"] < 1e-3
        and all(n == 8 and err < 1e-3 for n, err in m["live"])
    ):
        raise ValueError("Frozen replay mismatch")
    check = io.load(feed.data.data.file(6047 + i, "retire-" + name), PINS[6047 + i])
    for key in ("mlpInput", "residual", "gate", "logits"):
        np.testing.assert_allclose(x[key], check[key], atol=1e-5, rtol=0)
    calibration = np.stack([*new[i, [0, 2, 4]], old[i, 0]])
    score = prev.old.predict(x["scores"], calibration)
    return score[:, np.argsort(feed.order())].reshape(4, 2, feed.N, 8)


def report():
    r = feed.paired(io.load(feed.data.DEST, PINS[6039]))
    keys = np.tile(r["keys"], (2, 1, 1))
    counts = r["counts"].reshape(-1, 24, 2)
    direct = prev.old.direct.predict(keys, counts)[:, :, [0, 1]]
    switched = prev.filt.predict(keys, counts)[:, :, :1]
    ones = np.ones_like(switched)
    controls = np.concatenate([direct, switched, 1 - ones, ones], axis=-1)
    controls = controls[:, 16:].transpose(2, 0, 1).reshape(5, 2, feed.N, 8)
    old = io.load(prev.old.DEST, PINS[6043])["ab"]
    new = io.load(prev.DEST, PINS[6049])["ab"]
    p = np.stack([np.concatenate([one(i, old, new), controls]) for i in range(2)])
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Invalid probabilities")
    choice = p < prev.CUT
    np.testing.assert_allclose(p[:, :, 0, :, 0], p[:, :, 1, :, 0], atol=1e-5, rtol=0)
    np.testing.assert_array_equal(choice[:, :, 0, :, 0], choice[:, :, 1, :, 0])
    return {
        "run": 6056,
        "registration": feed.REG,
        "arms": ARMS,
        "sources": [PINS[j] for j in (6039, 6043, 6047, 6048, 6049, 6053, 6054, 6055)],
        "layout": "Model, policy, continued loss or return, fresh stream, decision 17 through 24.",
    }, {"prob": p, "choice": choice}


if __name__ == "__main__":
    io.save(DEST, *report())
