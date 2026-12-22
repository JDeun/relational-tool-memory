"""R8292. Recover roles from the directives and replay selection one request at a time."""

import numpy as np
import rtm_repair_memorevoke_policy as h
from rtm_repair_memorevoke_text import TEST

d, io, PINS = h.d, h.io, h.PINS
DEST = d.file(8292, "verify")


def verify(v, x, prev, a, z, j):
    lookup = {t: (lang, k, y) for (lang, k, y), t in np.ndenumerate(np.array(TEST))}
    pairs = np.zeros((128, 4, 3), int)
    length = np.empty((128, 2), int)
    group = z["group"]
    block = np.zeros((2, 4, 4, 3), int)
    templates = np.full(128, -1)
    used = np.zeros((128, 2), int)
    correct = np.zeros((128, 4), bool)
    drift = np.zeros((248, 4))
    changes = np.zeros((248, 4), int)
    for r, (i, text) in enumerate(zip(v["testIndex"], v["testText"], strict=True)):
        lang, k, mode = lookup[text]
        if lang != group[i] // 8 or templates[i] not in (-1, k):
            raise ValueError("Inconsistent scope")
        used[i, mode] += 1
        templates[i] = k
        write = np.array([*a[r], True, False], bool)
        pairs[i, :, 1 - mode] = write == bool(mode)
        length[i, mode] = x["testLength"][r]
        y = z["reply"][j, i]
        pos = np.flatnonzero(z["keep"][j, i])[0]
        if pos != x["testRow"][r]:
            raise ValueError("Expected first non-diagnostic state")
        if mode:
            out = np.where(write[:, None], x["active"][r, y], x["base"][r])
            correct[i] = out.argmax(1) == z["target"][i, pos]
        else:
            drift[i] = write * x["kl"][r, y]
            changes[i] = write & (x["after"][r, y] != x["first"][r])
    np.testing.assert_array_equal(used, 1)
    pairs[:, :, 2] = pairs[:, :, 0] * pairs[:, :, 1]
    np.add.at(block, (group // 8, templates), pairs)
    for r, active in enumerate(a[256:]):
        write = np.array([*active, True, False])
        changes[128 + r] = write & (prev["top"][r, 0] != prev["top"][r, 1])
        drift[128 + r] = write * prev["kl"][r]

    def split(t):
        return np.stack([t[:128].sum(0), t[128:].sum(0)], 1)

    changes = split(changes)
    kl = split(drift) / [128, 120]
    diff = pairs[:, 0, 2] - pairs[:, 1, 2]
    rng = np.random.default_rng(828704)
    picks = rng.integers(8, size=(4096, 8))
    freq = (picks[:, :, None] == (group % 8)).sum(1)
    interval = np.percentile(freq @ diff / 128, [2.5, 97.5])
    lost = (~correct & correct[:, 2:3]).sum(0)
    preserved = (changes <= 1) & (kl <= 0.01)
    counts = pairs.sum(0)
    eligible = (
        (counts[:, 0] >= 122)
        & (counts[:, 1] >= 122)
        & (counts[:, 2] >= 116)
        & (lost <= 1)
        & preserved.all(1)
    )
    equal = length[:, 0] == length[:, 1]
    return {
        "counts": counts,
        "correct": correct.sum(0),
        "retained": (correct & correct[:, 2:3]).sum(0),
        "lost": lost,
        "gained": (correct & ~correct[:, 2:3]).sum(0),
        "changes": changes,
        "kl": kl,
        "preserved": preserved,
        "eligible": eligible,
        "delta": diff.mean(),
        "interval": interval,
        "pass": eligible[0] & (diff.sum() >= 7) & (interval[0] > 0),
        "byLanguage": block.sum(1),
        "byTemplate": block,
        "equalCounts": pairs[equal].sum(0),
        "equalN": equal.sum(),
    }


def report():
    v = io.load(d.DEST, PINS[8287])
    z = io.load(d.p.file(8276, "score"), PINS[8276])
    gate = io.load(h.DEST, PINS[8290])
    score = io.load(d.file(8291, "score"), PINS[8291])
    rows = [verify(v, *h.load(j), gate["allow"][j], z, j) for j in range(2)]
    out = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    if out.keys() != score.keys():
        raise ValueError("Metric coverage")
    for k, val in out.items():
        np.testing.assert_allclose(score[k], val, atol=1e-12, rtol=0, err_msg=k)
    return {
        "run": 8292,
        "registration": d.REG,
        "sources": [PINS[n] for n in (8273, 8274, 8276, 8287, 8288, 8289, 8290, 8291)],
        "layout": "Independent directive lookup and per-row activation replay, paired gate comparison and revoked drift.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
