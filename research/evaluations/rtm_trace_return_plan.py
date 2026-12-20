"""R6070. Lock frozen choices for unseen shifts after an identical outage."""

import json

import numpy as np
import rtm_trace_return_feed as feed

old = feed.old
PINS = feed.PINS
io = feed.io
DEST = feed.data.data.file(6070, "return-plan")
ARMS = (
    "joint",
    "uniformWake",
    "off",
    "outside",
    "previous",
    "formula",
    "trained",
    "fixed7",
    "fixed12",
)


def forecasts(data_source, k, c, first, label, input_run):
    ab = io.load(old.DEST, PINS[6063])["ab"]
    fixed = old.control(k, c)[[1, 0], :, 16:].reshape(2, 4, data_source.N, 8)
    results = []
    for i, name in enumerate(data_source.MODELS):
        path = data_source.data.data.file(first + i, label + "-" + name)
        raw = io.load(path, PINS[first + i])
        meta = json.loads(path.read_text())
        previous, source = old.audit.archived(i)
        if (
            meta["revision"] != source["revision"]
            or meta["name"] != name
            or meta["registration"] != data_source.REG
            or meta["source"] != PINS[input_run]
            or meta["arms"] != list(ARMS[:7])
        ):
            raise ValueError("Frozen model mismatch")
        for key in ("gate", "mlpInput", "residual", "logits"):
            np.testing.assert_allclose(previous[key], raw[key], rtol=0, atol=1e-5)
        q = raw["query"][:, np.argsort(data_source.order())].reshape(
            7, 4, data_source.N, 8
        )
        for j, key in enumerate(("joint", "direct")):
            t = previous[key + "Dynamics"]
            _, p = old.audit.ref.reference(k, c, t[:4], *t[4:])
            np.testing.assert_allclose(
                p[:, 16:].reshape(4, data_source.N, 8), q[5 + j], atol=1e-11, rtol=0
            )
        p = old.old.old.predict(q[:5].reshape(5, -1), ab[i, [0, 0, 3, 4, 6]]).reshape(
            5, 4, data_source.N, 8
        )
        results.append(np.concatenate([p, q[5:], fixed]))
    prob = np.stack(results)
    for wi in range(1, 4):
        np.testing.assert_array_equal(prob[:, :, 0, :, 0], prob[:, :, wi, :, 0])
    if not np.all((prob >= 0) & (prob <= 1)):
        raise ValueError("Invalid probabilities")
    return prob


def report():
    _, k, c = feed.held(io.load(feed.data.DEST, PINS[6039]))
    prob = forecasts(feed, k, c, 6068, "return", 6067)
    return {
        "run": 6070,
        "registration": feed.REG,
        "sources": [PINS[n] for n in (6039, 6060, 6061, 6063, 6067, 6068, 6069)],
        "worlds": feed.WORLDS,
        "arms": ARMS,
        "threshold": old.CUT,
        "layout": "Model, arm, world, stream, final eight groups.",
    }, {"prob": prob, "choice": prob < old.CUT}


if __name__ == "__main__":
    io.save(DEST, *report())
