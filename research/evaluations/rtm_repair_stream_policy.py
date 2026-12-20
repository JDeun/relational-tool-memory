"""R6277. Lock one paid diagnostic per request for learned and direct methods."""

import json

import numpy as np
import rtm_repair_notice_policy as old
import rtm_repair_stream_data as data
import rtm_repair_stream_train as train

io = data.io
PINS = train.PINS
DEST = data.file(6277, "policy")
ARMS = (
    "delta",
    "episode",
    "relation",
    "absolute",
    "off",
    *train.METHODS,
    "linear",
    "outside",
)


def model(a, b, n, name):
    src = data.file(n, name)
    cap = io.load(src, PINS[n])
    dest = data.file(n + 3, "apply-" + name)
    v = io.load(dest, PINS[n + 3])
    meta = json.loads(dest.read_text())
    if (
        meta["sources"] != [PINS[k] for k in (6271, n, 6274, n - 9)]
        or meta["registration"] != data.REG
        or meta["revision"] != json.loads(src.read_text())["revision"]
    ):
        raise ValueError("Provenance")
    for seed, m in zip(train.SEEDS, meta["details"], strict=True):
        if (
            m["seed"] != seed
            or m["live"][0] != 24
            or m["live"][1] > 0.001
            or m["ratio"] > 0.10001
            or m["gap"] > 0.001
        ):
            raise ValueError("Frozen or live check")
    if v["general_flipCount"][:, 1].any() or v["general_maxLogit"][:, 1].max() > 0.001:
        raise ValueError("No-write interference")
    held = np.flatnonzero(a["family"] >= 3)
    np.testing.assert_array_equal(held, v["held"])
    x = cap["mlpInput"][:144].reshape(72, 2, -1)
    sim, sign, _ = old.check.features(a, x)
    np.testing.assert_allclose(sim, cap["similarity"], atol=1e-11, rtol=0)
    np.testing.assert_array_equal(sign, cap["signs"])
    raw = old.margin(cap["logits"][:96].astype(float).reshape(48, 2, 2))[held]
    inside = old.margin(v["logits"])
    before = np.broadcast_to(raw[:, None, None], inside[:, 0].shape)
    np.testing.assert_allclose(inside[:, 3], before, rtol=0, atol=0.002)
    prob = b["probability"]
    direct = raw[:, None, None] * (
        np.stack([prob, 1 - prob], -1) @ sign[held].reshape(-1, 2).T
    ).transpose(0, 1, 3, 2).reshape(2, len(train.METHODS), 24, 4, 64)
    return np.concatenate(
        [
            inside[:, :3] - before[:, None],
            inside[:, :1],
            before[:, None],
            direct,
            v["external"],
        ],
        1,
    )


def report():
    a = io.load(data.DEST, PINS[6271])
    b = io.load(train.DEST, PINS[6274])
    scores = np.stack([model(a, b, n, name) for n, name in enumerate(old.NAMES, 6272)])
    if scores.shape != (2, 2, len(ARMS), 24, 4, 64) or not np.isfinite(scores).all():
        raise ValueError("Policy coverage")
    return {
        "run": 6277,
        "registration": data.REG,
        "models": old.NAMES,
        "arms": ARMS,
        "sources": [PINS[k] for k in range(6271, 6277)],
        "layout": "Model, seed, arm, held notice, links, observed history. Negative inspects operation one. Recurrent is the matched GRU with direct readout, delta the internal write.",
    }, {
        "scores": scores,
        "choice": (scores < 0).astype(np.int8),
        "held": np.flatnonzero(a["family"] >= 3),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
