"""R6265. Lock decisions at unseen credit levels before applying the new law."""

import json

import numpy as np
import rtm_repair_credit_data as data
import rtm_repair_notice_policy as old

io = data.io
PINS = data.PINS
DEST = data.file(6265, "policy")
ARMS = (
    "delta",
    "absolute",
    "episode",
    "relation",
    "previous",
    "off",
    "direct",
    "recent",
    "historic",
    "projection",
    "linear",
    "outside",
)


def methods(v, cap, b, previous):
    hold = b["hold"]
    raw = old.margin(cap["capture_logits"][:96].reshape(48, 2, 2))
    sign = cap["signs"]
    weights = v["credit"][:, hold, :]
    linked = sign[:, :, None, :] * weights[:, None, :, :]
    direct = linked.sum(-1) * raw[:, None, None]
    projected = (linked * cap["similarity"][:, None, None]).sum(-1)
    recent, past = [
        np.broadcast_to(sign[:, :, i, None] * raw[:, None, None], direct.shape)
        for i in (0, 1)
    ]
    rules = np.stack([direct, recent, past, projected])
    logits = old.margin(v["logits"])
    before = np.broadcast_to(raw[:, None, None], logits[:, 0].shape)
    np.testing.assert_allclose(logits[:, 3], before, rtol=0, atol=0.002)
    arms = np.stack(
        [
            logits[:, 0] - before,
            logits[:, 0],
            logits[:, 1] - before,
            logits[:, 2] - before,
            np.broadcast_to(previous[:, 0, :, :, None], before.shape),
            before,
        ],
        1,
    )
    scores = np.concatenate(
        [arms, np.broadcast_to(rules, (2, *rules.shape)), v["external"][..., hold]], 1
    )
    if not np.isfinite(scores).all() or scores.shape != (2, len(ARMS), 48, 4, 4):
        raise ValueError("Incomplete methods")
    return scores


def report():
    b = io.load(data.DEST, PINS[6262])
    y = io.load(old.DEST, PINS[6257])
    result = []
    for i, name in enumerate(old.NAMES):
        path = data.file(i + 6263, name)
        v = io.load(path, PINS[i + 6263])
        meta = json.loads(path.read_text())
        capfile = old.data.file(6255 + i, name)
        cap = io.load(capfile, PINS[6255 + i])
        if (
            meta["revision"] != json.loads(capfile.read_text())["revision"]
            or meta["registration"] != data.REG
            or meta["sources"] != [PINS[k] for k in (6254, 6255 + i, 6262)]
        ):
            raise ValueError("Provenance")
        for seed, row in enumerate(meta["details"], 626202):
            if (
                row["seed"] != seed
                or row["ratio"] > 0.10001
                or row["offGap"] > 0.001
                or row["live"][0] != 24
                or row["live"][1] > 0.001
            ):
                raise ValueError("Model integrity")
        if (
            v["general_flipCount"][:, 1].any()
            or v["general_maxLogit"][:, 1].max() > 0.001
        ):
            raise ValueError("Unrelated interference")
        result.append(methods(v, cap, b, y["scores"][i]))
    scores = np.stack(result)
    return {
        "run": 6265,
        "registration": data.REG,
        "sources": [PINS[i] for i in (6255, 6256, 6257, 6262, 6263, 6264)],
        "models": old.NAMES,
        "arms": ARMS,
        "layout": "Model, seed, method, notice, linkage and held credit count. Scores use unmodified raw margin as the subtraction reference. Negative scores buy the second operation.",
    }, {"scores": scores, "choice": (scores < 0).astype(np.int8)}


if __name__ == "__main__":
    io.save(DEST, *report())
