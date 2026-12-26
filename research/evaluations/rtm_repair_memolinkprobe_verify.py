"""R8151. Replay coupled lookahead policies and all actual observations."""

import numpy as np
import rtm_repair_memolinkprobe_policy as p
from rtm_repair_memolinkprobe_replay import replay
from rtm_repair_memoorigin_replay import _belief, _posterior

io, PINS = p.io, p.PINS
DEST = p.file(8151, "verify")


def compare(a):
    return np.stack([a[..., 0] - a[..., 2:8].max(-1), a[..., 0] - a[..., 1]], -1) / 8192


def audit(d, h, z):
    eq = np.testing.assert_array_equal
    flags, errors, bits, cause = p.env()
    state = bits[:, 0] * 2 + bits[:, 1]
    code = np.array([[0, 1, 2, 3], [0, 2, 1, 3], [0, 0, 0, 0]])[cause, state]
    for k, a in {"truth": code, "state": state, "cause": cause}.items():
        eq(z[k], a)
    old = np.repeat(d["keys"][512:1024:16][:, [4, 6, 0, 0]], 256, axis=0)
    answers = np.column_stack((bits, cause == 0, cause == 1))
    eq(h["archive"], old ^ answers)
    eq(h["answer"], answers[np.arange(8192)[:, None, None], h["probe"]])
    eq(h["flag"], flags[..., :8])
    eq(h["errors"], errors[..., :8])
    eq(h["current"], flags[..., 8:])
    eq(h["obs"], errors[..., 8:] ^ bits.reshape(1024, 8, 2))
    _, belief = _belief(h["flag"], h["errors"])
    prob = _posterior(h["current"], h["obs"], belief)[:, :, 0].reshape(-1, 4)
    np.testing.assert_allclose(h["prob"], prob, atol=1e-12, rtol=0)
    paths = replay(prob, h)
    hits = np.column_stack((paths[:, :, 2], state, paths[:, 0, 0])) == code[:, None]
    by = np.array([part.sum(0) for part in np.split(hits, 32)])
    counts = by.sum(0)
    bins = np.array(
        [
            np.bincount(i, minlength=32)
            for i in np.random.default_rng(814903).integers(32, size=(4096, 32))
        ]
    )
    band = np.percentile(compare(bins @ by), [2.5, 97.5], axis=0).T
    delta = compare(counts)
    gate = delta[0] >= 0.02 and delta[1] >= 0.005 and band[:, 0].min() > 0
    correct = paths == code[:, None, None]
    effects = []
    for left, right in [(0, 1), (1, 2), (0, 2)]:
        shift = correct[:, 0, right].astype(int) - correct[:, 0, left].astype(int)
        effects.append([(shift > 0).sum(), (shift < 0).sum()])
    for i, j in np.ndindex(3, 4):
        keep = (cause == i) & (state == j)
        eq(z["strataN"][i, j], keep.sum())
        eq(z["strataHits"][i, j], hits[keep].sum(0))
    for k, a in {
        "byPair": by,
        "counts": counts,
        "delta": delta,
        "interval": band,
        "improved": gate,
        "trajectory": correct.sum(0),
        "effects": effects,
        "usage": np.eye(4, dtype=int)[h["probe"]].sum(0),
    }.items():
        eq(z[k], a)
    return {"counts": counts, "interval": band, "improved": np.array(gate)}


def report():
    d = io.load(p.source.DEST, PINS[8143])
    h = io.load(p.DEST, PINS[8149])
    z = io.load(p.file(8150, "score"), PINS[8150])
    return {
        "run": 8151,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8143, 8149, 8150)],
        "layout": "Reconstruct responses and source uncertainty, enumerate admissible branches, check outcomes and paired resamples.",
    }, audit(d, h, z)


if __name__ == "__main__":
    io.save(DEST, *report())
