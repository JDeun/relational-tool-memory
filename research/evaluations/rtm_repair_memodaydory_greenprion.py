"""The F reversal pairing is explicit and identical for all competitors."""

import json

import numpy as np
import rtm_repair_memodaydory_fernmerlin as f

SEEDS = range(64401001, 64401009)
SIZES = (8, 8, 16, 32)
FLIP = np.arange(4) ^ 1


def draw_panel(rng, e, b, shots=None):
    n = SIZES[e]
    truth = f.world(rng, n, b, f.CASES[e])
    row = np.arange(b)
    target = rng.integers(n, size=b)
    idx = rng.integers(n - 1, size=(b, 24))
    idx += idx >= target[:, None]
    y = f.draw(rng, truth[row[:, None], idx])
    h = np.zeros_like(truth, dtype=int)
    np.add.at(h, (row[:, None], idx, y), 1)
    turn = (rng.random(b) < 0.25).astype(int)
    dist = truth[row, target][:, np.arange(4)]
    events = f.draw(rng, np.broadcast_to(dist[:, None], (b, 6, 4))) ^ turn[:, None]
    k = rng.integers(4, size=b) if shots is None else np.full(b, shots)
    return (h, target, k, np.where(np.arange(4) < k[:, None], events[:, :4], -1)), (
        events[:, 4],
        events[:, 5],
        turn,
    )


def extra(data, check):
    h, t, k, v = data
    out = v.copy()
    out[np.arange(len(t)), k] = check
    return h, t, k + 1, out


def counts(seq):
    return (seq[:, :, None] == np.arange(4)).sum(1)


def kernel(h, t):
    row = np.arange(len(t))
    scores, arms, _ = f.candidates(h)
    a, p = f.mix(scores, arms)
    b, q = f.table(h)
    v, m = f.mix(np.stack((a, b), 1), np.stack([p, q], 1))
    return {
        name: (z, y[row, t])
        for name, z, y in (("full", v, m), ("fact", a, p), ("table", b, q))
    }


def combine(z0, p0, z1, p1):
    s = 1 / (1 + 3 * np.exp(np.clip(z0 - z1, -600, 600)))
    return (1 - s[:, None]) * p0 + s[:, None] * p1[:, FLIP], s


def given(prior, count):
    scores = (np.log(prior) * count).sum(1)
    rev = (np.log(prior[:, FLIP]) * count).sum(1)
    return combine(scores, prior, rev, prior)


def infer(data):
    h, t, k, seq = data
    local = counts(seq)
    row = np.arange(len(t))
    assert (h[row, t] == 0).all() and (k == local.sum(1)).all()
    baseline = kernel(h, t)
    prior = baseline["full"][1]
    simple, trust = given(prior, local)
    out = {
        "events": f.norm(local + 0.5),
        "relation": 0.75 * prior + 0.25 * prior[:, FLIP],
        "fixed": simple,
    }

    def update(block):
        x = h.copy()
        x[row, t] = block
        return kernel(x, t)

    left, right = update(local), update(local[:, FLIP])
    out["ignore"] = left["full"][1]
    for key in left:
        out[key], _ = combine(*left[key], *right[key])
    assert np.allclose(out["full"][k == 0], out["relation"][k == 0])
    return out, (prior, trust, baseline["fact"][1])


def score(pre, post, meta, k):
    _, y, turn = meta
    answer = np.column_stack([f.B[y], y])
    out = {}
    for a, p in pre.items():
        old = f.decide(p) == answer
        hit = f.decide(post[a]) == answer
        out[a] = np.r_[
            old.sum(0),
            hit.sum(0),
            (hit & ~old).sum(0),
            (~hit & old).sum(0),
            np.bincount(2 * turn + old[:, 2], minlength=4),
            np.bincount(2 * k + old[:, 2], minlength=8),
        ].tolist()
    return out


def run(rng, e, b=64):
    data, key = draw_panel(rng, e, b)
    pre, _ = infer(data)
    post, _ = infer(extra(data, key[0]))
    return score(pre, post, key, data[2])


def study(seeds=SEEDS):
    def batch(rng):
        return [run(rng, e) for e in range(4)]

    return [batch(np.random.default_rng(i)) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
