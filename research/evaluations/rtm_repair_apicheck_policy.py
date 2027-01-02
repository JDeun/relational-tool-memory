"""R7429. Blind allocation of eight tool results within each 32-request batch."""

import numpy as np
import rtm_repair_apibind_policy as api

io, PINS, src = api.io, api.PINS, api.src
REG = "a38a8820f680c153b48f33b59ed9dbf3f259d4d5"
SEED = 742901


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-apicheck-{label}.json"


DEST = file(7429, "policy")


def assign():
    rng = np.random.default_rng(SEED)
    offsets = rng.permutation(np.tile(np.arange(16), 2))
    tie = np.stack([rng.permutation(32) for _ in range(16)])
    cell = np.arange(16)[:, None] ^ offsets
    language, order, display, key = np.unravel_index(cell, (2, 2, 2, 2))
    event = np.arange(32)[None, :] * 4 + language * 2 + order
    return {"event": event, "display": display, "key": key, "tie": tie}


def choose(values, tie):
    if (
        values.shape[-2:] != (16, 32)
        or not np.isfinite(values).all()
        or tie.shape != (16, 32)
    ):
        raise ValueError("Expected sixteen complete batches")
    if not (np.sort(tie) == np.arange(32)).all():
        raise ValueError("Repeated tie ranks")
    order = np.lexsort((np.broadcast_to(tie, values.shape), values), axis=-1)
    return np.argsort(order, axis=-1) < 8


def bind(r, prior, d):
    m = r["logits"].astype(float)
    margin = m[..., 0] - m[..., 1]
    first = np.array([5, 1])
    delta = margin[first] - margin[first + 1]
    event, display, key = (d[x] for x in ("event", "display", "key"))
    strength = delta[:, 64 + 2 * event + display]
    vote = api.base.old.sign(strength) * (1 - 2 * key) * (1 - 2 * display)
    np.testing.assert_array_equal(
        vote, np.moveaxis(prior[event, display, key][..., [0, 3]], -1, 0)
    )
    return vote, abs(strength)


def inputs():
    return [
        io.load(src.file(i, name), PINS[i]) for i, name in enumerate(src.MODELS, 7412)
    ], io.load(api.DEST, PINS[7414])


def report():
    raw, prior = inputs()
    if not np.array_equal(prior["selected"], [1, 1]):
        raise ValueError("Unfrozen layers")
    d = assign()
    out = [bind(r, v, d) for r, v in zip(raw, prior["votes"], strict=True)]
    votes = np.stack([r[0] for r in out])
    score = np.stack([r[1] for r in out])
    return {
        "run": 7429,
        "registration": REG,
        "sources": [PINS[i] for i in (7412, 7413, 7414)],
        "layout": "Bilingual balanced batches, one request per item. Model, copy/text, batch, item. Ranks use absolute single-display key contrast only. True returns are absent.",
    }, {
        **d,
        "votes": votes,
        "margin": score,
        "low": choose(score, d["tie"]),
        "high": choose(-score, d["tie"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
