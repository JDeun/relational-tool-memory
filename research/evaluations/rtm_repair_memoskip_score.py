"""R7543. Match the rate of repeat calls within each language and error regime."""

import numpy as np
import rtm_repair_memoskip_policy as p
from rtm_repair_memobind_score import holm

io, PINS = p.io, p.PINS
DEST = p.file(7543, "score")
LOCK = "0aed7a11df936e20562aabcd81263e262e742783989d8d3e3e33e4e430db9faf"
COMMIT = "4c6b48b19e1f93ab4900a145b191b95f6104d377"

DEN = 2 * 20 * 20 * 2 * 2 * 20


def conditional(z, rate):
    joint, single, repeat, past = (z[k] for k in ("joint", "single", "repeat", "past"))
    a, b = np.rint(rate * 20).astype(int)
    counts = np.zeros((2, 7, 32, 8), np.int64)
    # Repeat if conflict, always repeat, use both without a repeat, check only,
    # and agreement-based repeat using the cosine selector for every reader.
    points = np.zeros((2, 7, 32, 8, 3, 5), np.int64)
    for w, i, j in np.ndindex(2, 2, 2):
        weight = (a if w != i else 20 - a) * (b if w != j else 20 - b)
        now = repeat[..., i, j]
        left = np.rint(2 * past[..., i, j]).astype(np.int64)
        counts += weight * now
        score = 1 + joint.astype(np.int64) * (1 - 2 * w)
        keep = score[..., i, j, None]
        only = 1 + single[..., i, j, None].astype(np.int64) * (1 - 2 * w)

        def outcomes(clean, wrong, base=keep):
            noisy = 9 * clean + wrong
            return np.stack((20 * clean, 2 * noisy, 10 * base[..., 0] + noisy), -1)

        first = outcomes(score[..., w, j], score[..., 1 - w, j])
        second = outcomes(score[..., i, w], score[..., i, 1 - w])

        def choose(prob, f=first, s=second):
            return prob[..., None] * f + (2 - prob[..., None]) * s

        forced = choose(left)
        points[..., 0] += weight * np.where(now[..., None], forced, 40 * keep)
        points[..., 1] += weight * forced
        points[..., 2] += weight * 40 * keep
        points[..., 3] += weight * 40 * only
        shared = np.where(now[:, 6:7, ..., None], choose(left[:, 6:7]), 40 * keep)
        points[..., 4] += weight * shared
    counts = counts.reshape(2, 7, 32, 2, 4).mean((2, 4)) / 800
    lang = points.reshape(2, 7, 32, 2, 4, 3, 5).mean((2, 4)) / DEN
    # The random selector is independent of both observed records, conditional
    # on the reader, language, and environment. It uses the same large side.
    random = lang[..., 2] + counts[..., None] * (lang[..., 1] - lang[..., 2])
    total = np.concatenate([lang[..., :2], random[..., None], lang[..., 2:]], -1).mean(
        2
    )
    return counts, total, points[..., 1, 4]


def test_shared(v):
    lang = v.reshape(2, 7, 32, 2, 4).sum((2, 4))
    style = v.reshape(2, 7, 2, 16, 8).sum((2, 4))
    delta = style[:, :1] - style[:, 1:]
    signs = 1 - 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1)
    tail = np.abs(signs @ delta.reshape(12, 16).T)
    raw = (tail >= np.abs(delta.sum(-1)).reshape(1, 12)).mean(0).reshape(2, 6)
    adjusted = holm(raw)
    passed = (
        (adjusted <= 0.05)
        & (lang[:, :1] > lang[:, 1:]).all(2)
        & (delta.sum(2) * 100 >= 2 * 5 * 32 * 8 * DEN)
    )
    return raw, adjusted, passed


def evaluate(z):
    v, s, t, f = [z[k] for k in ("joint", "single", "repeat", "past")]
    if (
        any(a.shape != (2, 7, 32, 8, 2, 2) for a in (v, s, t, f))
        or t.dtype.kind != "b"
        or any(a.dtype.kind != "i" or not np.isin(a, (-1, 0, 1)).all() for a in (v, s))
        or not np.isin(f, (0, 0.5, 1)).all()
        or not np.array_equal(z["rates"], p.RATES)
        or not np.array_equal(z["readers"], p.METHODS[:7])
    ):
        raise ValueError("Unmatched readers")
    result = [conditional(z, e) for e in p.RATES]
    counts = np.stack([a for a, _, _ in result], 2)
    expected = np.stack([b for _, b, _ in result], 3)
    means = expected.mean(3)
    usage = counts.mean((2, 3))
    delta = means[..., 0] - means[..., 1]
    valid = (
        (usage <= 0.80 + 1e-12)
        & (delta[..., 0] >= -0.005 - 1e-12)
        & (delta[..., 1:] >= -1e-12).all(-1)
        & (means[..., 0] >= means[..., 2] - 1e-12).all(-1)
    )
    np.testing.assert_allclose(
        expected[:, 6, ..., 0], expected[:, 6, ..., 5], atol=1e-12, rtol=0
    )
    pv, adjusted, passed = test_shared(sum(t for _, _, t in result))
    return {
        "expected": expected,
        "counts": counts,
        "means": means,
        "valid": valid,
        "usage": usage,
        "p": pv,
        "adjusted": adjusted,
        "passed": passed,
    }


def report():
    if LOCK != PINS[7542]:
        raise ValueError("Changed selection")
    return {
        "run": 7543,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, reader, repeat quality, error pair, policy. Policies selective, always, matched random, never, latest alone, common cosine. Joint test uses common selection with independent 10 percent error.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
