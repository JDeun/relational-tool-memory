"""R1750–51. Separate true transmission repairs and verification of intact replies."""

import json

import numpy as np
import rtm_trust_cause_three_score as grade
import torch

audit, reader = grade.audit, grade.reader
seal = audit.seal
THREE = "33167a6366ecf85bada2fc18bebf9fa5b5ee2649de5e59597a123b2a385ab343"
STOP = "e6144314bb39396d66fdb9f2b98610f1c76901b88002d0b8d611d9fa2214cc5f"


def load():
    source = reader.root / "rtm-autoresearch-1744-trial.json"
    next_source = reader.root / "rtm-autoresearch-1749-three.json"
    assert reader.sha(source) == audit.REF and reader.sha(next_source) == THREE
    first, last = [json.loads(p.read_bytes()) for p in (source, next_source)]
    assert last["source"] == STOP
    items, key, data, choices = seal.load()
    assert first["seal"] == key
    y = []
    for e in items:
        v = e["version"]
        path = seal.target(v)
        assert reader.sha(path) == first["source"][str(v)]["sha256"]
        y.append(audit.trial.decode(e, reader.panel.b.fresh.read(path), key)[0])
    valid = np.array([it["matched"] for it in items], bool).ravel()
    names = ("internal", "direct", "no_episode")
    single = {k: np.left_shift(np.uint8(1), choices[k].astype(np.uint8)) for k in names}
    triple = grade.load(STOP)
    return (
        data,
        np.stack(y).reshape(256, 64),
        valid,
        [
            (1, first, single),
            (3, last, {k: triple[k] for k in (*names, "transferred")}),
        ],
    )


def range_of_gain(a, b, delay, original, omitted):
    # A binary target makes squared error monotone between two probabilities.
    # Cases where both policies choose the same action cancel identically.
    i = a & ~b
    j = b & ~a
    g = delay - original
    h = delay - omitted
    lo = np.where(i, np.minimum(g, h), np.where(j, -np.maximum(g, h), 0.0))
    hi = np.where(i, np.maximum(g, h), np.where(j, -np.minimum(g, h), 0.0))
    return lo, hi


def evaluate(data, y, valid, budget, doc, actions):
    check, index, q, p, _ = data
    prob = audit.distribution()
    names = ("intactNow", "intactLater", "flippedNow", "flippedLater")
    parts = {k: np.zeros((4, len(y))) for k in actions}
    bounds = np.zeros((2, len(y)))
    for t in range(8):
        # Aggregate by the history known after the current correction. A branch is
        # used only for scoring. No choices are made here.
        count = 2 ** (t + 1)
        take = {}
        for k, v in actions.items():
            prefix = ((v >> t) & 1).reshape(len(y), count, -1)
            assert (prefix == prefix[:, :, :1]).all()
            take[k] = prefix[:, :, 0].astype(bool)
        i, j = np.nonzero(index == t)
        start = np.flatnonzero(np.r_[True, i[1:] != i[:-1]])
        is_now = check[i, j]
        true_loss = (p[0, i, j] - y[i, j]) ** 2
        omit_loss = (p[2, i, j] - y[i, j]) ** 2
        for h, w in enumerate(prob[t + 1]):
            bit = h % 2
            prior = prob[t + 1][2 * (h // 2) : 2 * (h // 2) + 2]
            a = prior[0] * q[bit, i, j]
            b = prior[1] * q[1 - bit, i, j]
            delayed = (a * p[bit, i, j] + b * p[1 - bit, i, j]) / (a + b)
            loss = (delayed - y[i, j]) ** 2
            delta = w * (loss - true_loss)
            now = np.add.reduceat(is_now * delta, start)
            later = np.add.reduceat((~is_now) * delta, start)
            for k, v in take.items():
                parts[k][2 * bit] += v[:, h] * now
                parts[k][2 * bit + 1] += v[:, h] * later
            limits = range_of_gain(
                take["internal"][i, h], take["direct"][i, h], loss, true_loss, omit_loss
            )
            for dest, limit in zip(bounds, limits, strict=True):
                dest += w * np.add.reduceat(limit, start)
    total = parts["internal"] - parts["direct"]
    assert (total.sum(0) >= bounds[0] - 1e-10).all() and (
        total.sum(0) <= bounds[1] + 1e-10
    ).all()
    out = {}
    for name, start in (("usual", 0), ("shifted", 128)):
        idx = np.flatnonzero(valid[start : start + 128]) + start
        ref = doc["panels"][name]["brier"]
        detail = {
            k: dict(zip(names, (v[:, idx].mean(1) / 64).tolist(), strict=True))
            for k, v in (parts | {"internalVsDirect": total}).items()
        }
        for k in actions:
            diff = sum(detail[k].values()) - sum(detail["internal"].values())
            assert abs(diff - (ref["internal"] - ref[k])) < 1e-12
            if budget == 1:
                assert abs(sum(detail[k].values()) - (ref["delayed"] - ref[k])) < 1e-12
        lo, hi = bounds[:, idx].mean(1) / 64
        out[name] = {
            "contributions": detail,
            "minimumVsDirect": float(lo),
            "maximumVsDirect": float(hi),
            "excluded": bool(hi < 0.0005),
        }
    return out


def report():
    data, y, valid, groups = load()
    return {
        "runs": [1750, 1751],
        "sources": [audit.REF, THREE],
        "exploratory": True,
        "budgets": {
            k: evaluate(data, y, valid, k, doc, acts) for k, doc, acts in groups
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
