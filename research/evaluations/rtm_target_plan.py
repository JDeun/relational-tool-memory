"""R5996. Freeze matched-count trust decisions before decoding situation order."""

import json

import numpy as np
import rtm_clause_agreement as old
import rtm_target_text as text

d = old.d
DEST = d.file(5996, "target-plan")
ARMS = (
    "split",
    "high",
    "low",
    "pooled",
    "skipConflict",
    "size",
    "ignore",
    "episode",
    "relation",
)
SOURCES = (5977, 5978, 5987, 5990, 5993, 5994, 5995)


def mix():
    return np.random.default_rng(599302).permutation(96)


def features(i):
    name = d.feed.MODELS[i]
    source = d.file(5977 + i, "clause-" + name)
    new = d.file(5994 + i, "target-" + name)
    meta = json.loads(new.read_text())
    raw = d.io.load(new, d.PINS[5994 + i])
    prev = json.loads(source.read_text())
    if not (
        meta["registration"] == text.REG
        and meta["source"] == d.PINS[5993]
        and meta["name"] == name
        and meta["revision"] == prev["revision"]
        and meta["ordinary"] == [6, 0]
        and meta["records"]["tokenIds"] == prev["records"]["tokenIds"]
    ):
        raise ValueError("Model or input mismatch")
    fixed = d.io.load(source, d.PINS[5977 + i])["record_hidden"][
        np.argsort(d.feed.text.order()[1])[:96]
    ]
    fresh = raw["hidden"][np.argsort(text.order())].reshape(2, 96, -1)
    # Only training pairs fit the lookup. Keep the calibration phrases as padding.
    ids = d.feed.links()
    ids[96:] = ids[96:][mix()]
    values = []
    for batch in fresh:
        records = np.vstack([fixed, batch])
        memory = d.memory.retrieve(records, ids)
        d.audit.check(records, ids, memory["episode"], memory["relation"])
        values.append(memory["axes"][:, 96:])
    return np.stack(values)


def decide(axes, low, high, pooled, scale):
    if (
        axes.shape != (3, 96, 2)
        or not np.isfinite(axes).all()
        or not 0.5 <= low <= pooled <= high <= 1
    ):
        raise ValueError("Invalid memories or reliability")
    product, episode, relation = axes.prod(-1)
    agree = (np.sign(axes[1]) == np.sign(axes[2])).all(-1)

    def signed(conf, x=product):
        return (conf - 0.5) * np.sign(x)

    margin = np.stack(
        [
            signed(np.where(agree, high, low)),
            signed(high),
            signed(low),
            signed(pooled),
            signed(np.where(agree, high, 0.5)),
            0.5 * np.tanh(product * scale / 2),
            signed(0.5),
            signed(pooled, episode),
            signed(pooled, relation),
        ]
    )
    sender = 0.5 + margin[:, None, :] * (2 * d.policy.Q[:, None] - 1)
    states = d.policy.states(sender)
    return {
        "agree": agree,
        "sender": sender,
        "states": states,
        **d.policy.inspect(states),
    }


def report():
    params = d.io.load(old.DEST, d.PINS[5990])["reliability"]
    size = d.io.load(old.source.DEST, d.PINS[5987])["scale"][:, 4]
    results = []
    for i in range(2):
        for x in features(i):
            y = decide(x, *params[i, 1], params[i, 3, 0], size[i])
            results.append({"axes": x, **y})
    arrays = {}
    for k in results[0]:
        z = np.stack([m[k] for m in results])
        arrays[k] = z.reshape(2, 2, *z.shape[1:])
    return {
        "run": 5996,
        "registration": text.REG,
        "arms": ARMS,
        "models": d.feed.MODELS,
        "axes": "Model, cohort, arm, history, shuffled notice, family, plan triple. Memory axes have model, cohort, memory, shuffled notice, role or event.",
        "sources": [d.PINS[n] for n in SOURCES],
    }, arrays


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
