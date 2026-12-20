"""R6002. Hold the actor, payload, event meaning and memory weights constant."""

import json

import numpy as np
import rtm_polar_text as text
import rtm_target_plan as base

d = base.d
DEST = d.file(6002, "polar-plan")
ARMS = (
    "negate",
    "size",
    "split",
    "pooled",
    "episode",
    "relation",
    "ignore",
    "literal",
    "averageBoth",
)
SOURCES = (5977, 5978, 5987, 5990, 5993, 5994, 5995, 5996, 5999, 6000, 6001)


def parse(phrase):
    tokens = phrase.split()
    if tokens[:2] == ["uses", "the"]:
        sign = 1
        v = tokens[2]
    elif tokens[:4] == ["does", "not", "use", "the"]:
        sign = -1
        v = tokens[4]
    else:
        raise ValueError("Unexpected predicate")
    if v not in ("old", "new"):
        raise ValueError("Unknown version")
    return sign, sign * (1 if v == "new" else -1)


def axes(i):
    name = d.feed.MODELS[i]
    prev = d.file(5977 + i, "clause-" + name)
    actors = d.file(5994 + i, "target-" + name)
    path = d.file(6000 + i, "polar-" + name)
    m = json.loads(path.read_text())
    if not (
        m["source"] == d.PINS[5999]
        and m["registration"] == text.REG
        and m["ordinary"] == [6, 0]
        and m["name"] == name
        and m["revision"]
        == json.loads(prev.read_text())["revision"]
        == json.loads(actors.read_text())["revision"]
    ):
        raise ValueError("Record mismatch")
    keep = d.io.load(prev, d.PINS[5977 + i])["record_hidden"][
        np.argsort(d.feed.text.order()[1])[:96]
    ]
    subject = d.io.load(actors, d.PINS[5994 + i])["hidden"][
        np.argsort(base.text.order())
    ].reshape(2, 24, 4, -1)[:, :, :2]
    updates = d.io.load(path, d.PINS[6000 + i])["hidden"][
        np.argsort(text.order())
    ].reshape(2, 2, 24, 2, -1)
    idx = d.feed.links()
    idx[96:] = idx[96:][base.mix()]
    out = []
    for j, b in np.ndindex(2, 2):
        fresh = np.concatenate((subject[b], updates[j, b]), axis=1).reshape(96, -1)
        records = np.concatenate((keep, fresh))
        y = d.memory.retrieve(records, idx)
        d.audit.check(records, idx, y["episode"], y["relation"])
        out.append(y["axes"][:, 96:])
    a = np.stack(out).reshape(2, 2, 3, 96, 2)
    ref = d.io.load(base.DEST, d.PINS[5996])["axes"][i, ..., 0]
    for z in a:
        np.testing.assert_allclose(z[..., 0], ref, atol=1e-12, rtol=0)
    return a


def literals():
    # The hand-written comparator sees only the first predicate text per notice.
    predicates = text.pairs().reshape(2, 2, 48)
    first = d.feed.links()[96:, 1, 0][base.mix()]
    ids = ((first - 96) // 4) * 2 + first % 2
    return np.array([parse(x) for x in predicates[:, :, ids].flat]).reshape(2, 2, 96, 2)


def decide(a, params, scale, words):
    pooled = params[3, 0]
    avg = a[:, :, 0, :, 1].mean(0)
    results = []
    for j, b in np.ndindex(2, 2):
        features = a[j, b]
        y = base.decide(features, *params[1], pooled, scale)
        role, event = features[0].T
        signs, truth = words[j, b].T
        custom = np.stack([role * event * signs, role * truth, role * avg[b]])
        prob = d.policy.attenuate(
            d.policy.orient(custom).swapaxes(0, 1) * scale, d.policy.Q
        )
        # Base order: split, high, low, pooled, skip, size, ignore, episode, relation.
        sender = np.concatenate((prob[:1], y["sender"][[5, 0, 3, 7, 8, 6]], prob[1:]))
        r = d.policy.inspect(d.policy.states(sender))
        results.append({"sender": sender, "agree": y["agree"], **r})
    return {
        k: np.stack([x[k] for x in results]).reshape(2, 2, *results[0][k].shape)
        for k in results[0]
    }


def report():
    params = d.io.load(base.old.DEST, d.PINS[5990])["reliability"]
    scale = d.io.load(base.old.source.DEST, d.PINS[5987])["scale"][:, 4]
    features = np.stack([axes(i) for i in range(2)])
    words = literals()
    results = [decide(features[i], params[i], scale[i], words) for i in (0, 1)]
    return {
        "run": 6002,
        "registration": text.REG,
        "arms": ARMS,
        "models": d.feed.MODELS,
        "sources": [d.PINS[n] for n in SOURCES],
        "layout": "Model, style (affirmative, negative), field (industry, service), then R5996 axes. Words: style, field, shuffled notice, polarity and parsed first version.",
    }, {
        "axes": features,
        "words": words,
        **{k: np.stack([x[k] for x in results]) for k in results[0]},
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
