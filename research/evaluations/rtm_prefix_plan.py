"""R5873. Calibrate on past tools only. Lock selective and shared checks for transfer."""

import json

import numpy as np
import rtm_identifier_once as once
import rtm_identifier_policy as inspect
import rtm_prefix_locks as locks
import rtm_prefix_transfer_data as data

io = data.io
pred = once.pred
MODELS = ("qwen", "gemma")
ARMS = ("attention", "direct", "swapped", "table", "neutral", "single")
RULES = ("own", "common")
SOURCE = "2366d23ef37cf95d6726b7e9c5280ee9d6ee5ea5402fcce06ea7aa2b5e4615b0"
TABLE = (
    "7dfc42661631228bc3e1b4baefdcc8911cc7e451c2df0016ec070aa267daa389",
    "826f1ee13f60c577334804baad931eab57cced2684f6b6902623ecfa65a47602",
)
ATTENTION = (locks.PINS.get(5871), locks.PINS.get(5872))
DEST = data.file(5873, "plan")


def load(i):
    name = MODELS[i]
    values = []
    metadata = []
    for n, kind, lock in ((5869, "table", TABLE[i]), (5871, "attention", ATTENTION[i])):
        path = data.file(n + i, kind + "-" + name)
        if not lock:
            raise ValueError("The read has not been pinned yet")
        arrays = io.load(path, lock)
        m = json.loads(path.read_text())
        if (
            m["run"] != n + i
            or m["name"] != name
            or m["registration"] != data.REG
            or m["source"] != SOURCE
            or m["ordinary"] != [6, 0]
        ):
            raise ValueError("Changed experimental conditions")
        values.append(arrays)
        metadata.append(m)
    a, b = metadata
    if (
        a["groups"] != 56
        or a["maxError"] > 0.001
        or a["revision"] != b["revision"]
        or a["labels"] != b["labels"]
        or b["restored"] != 0
        or b["blockIndex"] != b["depth"] // 2
        or not b["audited"]
        or b["scale"] != 0.05
    ):
        raise ValueError("Unverified comparison")
    return values


def paired(logits, display):
    if logits.shape != (224, 2) or not np.isfinite(logits).all():
        raise ValueError("Bad A/B outputs")
    scores = pred.ridge.grouped(logits[:, 0] - logits[:, 1], display)
    scale, loss = pred.cal.calibrate(scores[:64], pred.Y)
    z = pred.cal.balanced(scores)
    p = pred.cal.sigmoid(scale * z[64:])
    return {"scale": scale, "cv": loss, "score": z, "prob": np.stack([p, 1 - p])}


def estimate(table, attention):
    order = data.old.orders()[1]
    other = data.orders()[2]
    logits = attention["logits"].astype(float)
    if logits.shape != (3, 224, 2):
        raise ValueError("Invalid readout")
    full = [paired(arm, order) for arm in logits]
    full.append(paired(table["logits"], other))
    full.append(paired(np.zeros_like(logits[0]), order))
    single = [
        once.select(logits[1], attention["lengths"], order, coin)
        for coin in once.draws()
    ]
    vals = full + single
    raw = {k: np.stack([v[k] for v in vals]) for k in full[0]}
    for k in ("bias", "tokens", "index"):
        raw["single_" + k] = np.stack([v[k] for v in single])
    raw.update(inspect.plan(raw["prob"]))
    common = np.random.default_rng(586303).permutation(48) < 12
    raw["mask"] = np.stack([raw["mask"], np.broadcast_to(common, raw["mask"].shape)])
    np.testing.assert_array_equal(raw["mask"][:, :, 0], raw["mask"][:, :, 1])
    np.testing.assert_array_equal(raw["order"][:, 0], raw["order"][:, 1])
    np.testing.assert_array_equal(raw["prob"][4], 0.5)
    return raw


def report():
    rows = [estimate(*load(i)) for i in range(2)]
    raw = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    return {
        "registration": data.REG,
        "run": 5873,
        "models": MODELS,
        "sources": [TABLE, ATTENTION],
        "arms": ARMS,
        "rules": RULES,
        "axes": "prob [model,method,direction,request]. mask includes schedule after model. 32 separate single draws from row 5 onward. score has 64 development first.",
    }, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
