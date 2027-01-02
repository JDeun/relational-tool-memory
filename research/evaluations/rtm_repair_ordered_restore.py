"""R6455. Verify both source corrections and the general inactive path."""

import json

import numpy as np
import rtm_repair_ordered_policy as policy

io = policy.io
PINS = policy.PINS
DEST = policy.data.file(6455, "restore")


def audit(details, u):
    replay = np.array(
        [[row["live"][0], row["live"][1], row["gap"], row["ratio"]] for row in details]
    )
    ordinary = u["ordinary_flipCount"]
    diff = u["ordinary_maxLogit"]
    change = u["repair"]
    if (
        not np.isfinite(replay).all()
        or not np.isfinite(change).all()
        or not np.isfinite(diff).all()
    ):
        raise ValueError("Nonfinite audit")
    if (
        (replay[:, 0] != 24).any()
        or (replay[:, 1:3] > 0.001).any()
        or (replay[:, 3] > 0.10001).any()
    ):
        raise ValueError("Replay mismatch")
    if (
        change.shape != (2, 6, 2, 4)
        or (change <= 0).any()
        or (change[..., 2:] > 128).any()
    ):
        raise ValueError("Missing response change or correction")
    if (
        ordinary[:, 1].any()
        or (diff[:, 1] > 0.001).any()
        or u["ordinary_choice"].shape != (2, 3, 24, 2)
    ):
        raise ValueError("Inactive control failure")
    return {"check": replay, "changed": change, "flip": ordinary, "gap": diff}


def report():
    rows = []
    for j, name in enumerate(policy.MODELS):
        path = policy.data.file(6449 + j, "apply-" + name)
        rows.append(
            audit(
                json.loads(path.read_text())["details"], io.load(path, PINS[6449 + j])
            )
        )
    return {
        "run": 6455,
        "registration": policy.data.REG,
        "sources": [PINS[6449], PINS[6450]],
        "layout": "By model, seed. Check columns count, live replay max error, zero-write max error, norm ratio. Changed records by sampled ticket and altered source give max hidden/logit change and changed count. Exact equality after correction required by R6449/50 before saving. Flip and gap for baseline, inactive and forced activation.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
