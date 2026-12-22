"""R8154. Independently check the decisions and both realized service transfers."""

import numpy as np
import rtm_repair_memolinkexpand_policy as p
from rtm_repair_memolinkexpand_replay import replay
from rtm_repair_memoorigin_replay import _belief, _posterior

io, PINS = p.io, p.PINS
DEST = p.file(8154, "verify")


def target(state, code):
    # Use string truth tables and explicit reversal of service order.
    result = []
    for s, c in zip(state, code, strict=True):
        a, b, both = map(int, f"{c:03b}")
        table = (0, b, a, both)
        result.append(2 * table[s] + table[(0, 2, 1, 3)[s]])
    return np.array(result)


def gain(total):
    return (
        total[..., :1]
        - np.stack((total[..., 1], total[..., 3], total[..., 4:].max(-1)), -1)
    ) / 16384


def audit(h, d, z):
    eq = np.testing.assert_array_equal
    flags, errors, bits, code = p.world()
    st = bits[:, 0] * 2 + bits[:, 1]
    fut = p.future()
    for k, v in {"state": st, "nextState": fut, "code": code}.items():
        eq(z[k], v)
    old = np.repeat(d["keys"][512:1024:16][:, [4, 6, 0, 0, 0]], 256, axis=0)
    raw = np.column_stack((bits, code // 4, (code // 2) % 2, code % 2))
    eq(h["archive"], old ^ raw)
    eq(h["answer"], raw[np.arange(8192)[:, None, None], h["probe"]])
    obs = bits.reshape(1024, 8, 2) ^ errors[:, :, 8:]
    for k, v in {
        "flag": flags[:, :, :8],
        "errors": errors[:, :, :8],
        "currentFlags": flags[:, :, 8:],
        "obs": obs,
    }.items():
        eq(h[k], v)
    _, b = _belief(flags[..., :8], errors[..., :8])
    prob = _posterior(flags[..., 8:], obs, b)[:, :, 0].reshape(-1, 4)
    np.testing.assert_allclose(h["prob"], prob, rtol=0, atol=1e-12)
    now, later, detected = replay(prob, h)
    realized = np.take_along_axis(later, (fut - 1)[:, None, None], 2)[..., 0]
    hits = np.stack(
        [now == target(st, code)[:, None], realized == target(fut, code)[:, None]], -1
    )
    counts = hits.sum(0)
    by = np.stack([chunk.sum((0, 2)) for chunk in np.split(hits, 32)])
    total = counts.sum(1)
    delta = gain(total)
    freq = np.array(
        [
            np.bincount(i, minlength=32)
            for i in np.random.default_rng(815204).integers(32, size=(4096, 32))
        ]
    )
    band = np.percentile(gain(freq @ by), [2.5, 97.5], axis=0).T
    gate = (delta >= [0.01, 0.01, 0.005]).all() and band[:, 0].min() > 0
    novelty = np.isin(code, [1, 2, 4, 6, 7])[:, None]
    diag = np.stack(
        [detected & novelty, detected & ~novelty, ~detected & novelty], -1
    ).sum(0)
    for i in range(8):
        eq(z["codeHits"][i], hits[code == i].sum(0))
        eq(z["codeN"][i], (code == i).sum())
    for k, a in {
        "counts": counts,
        "byPair": by,
        "rate": total / 16384,
        "delta": delta,
        "interval": band,
        "improved": gate,
        "novelCounts": diag,
        "usage": np.eye(5, dtype=int)[h["probe"]].sum(0),
    }.items():
        eq(z[k], a)
    return {
        "counts": counts,
        "delta": delta,
        "interval": band,
        "novelCounts": diag,
        "improved": np.array(gate),
    }


def report():
    h = io.load(p.DEST, PINS[8152])
    d = io.load(p.source.DEST, PINS[8143])
    z = io.load(p.file(8153, "score"), PINS[8153])
    return {
        "run": 8154,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8143, 8152, 8153)],
        "layout": "Independent enumeration of 32 state/rule assignments, observed and subsequent decisions, observed novelty and service bootstrap.",
    }, audit(h, d, z)


if __name__ == "__main__":
    io.save(DEST, *report())
