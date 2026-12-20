"""R5612/13. Learn past reliability before observing the second reply."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_reliability_symmetry as sym
import torch

from research.runtime import rtm_source_reliability as gate

base = sym.base
source = base.source
REG = "4e9ba3bc3facdb32ca3f003df1025862ed2d942d"
PRIOR = "bd7293d1e99f6e6aa6557c7e9358387088a8dad66c3397ae383832204f75200e"
NAMES = (*base.NAMES[:6], "counts", "off")
TRAIN = base.TRAIN & (base.D == 0)


def training(parent):
    mass, success = [], []
    e, _, q = source.BITS.T
    for n, k in zip(base.N[TRAIN], base.K[TRAIN], strict=True):
        row = parent["stable"][str(n)]["counts"][k]
        # Only the joint outcomes of E,R,Q and Y=(E==C) enter supervision.
        joint = np.array([a["labelMass"] for a in row["rows"]])
        hit = joint[np.arange(8), (e == q).astype(int)].sum()
        mass.append(joint.sum() / len(source.TRAIN))
        success.append(hit / joint.sum())
    return np.array(mass), np.array(success)


def initial(x):
    before = x[:, base.BASE_SWITCH, 0]
    np.testing.assert_allclose(before[:, :, ::2], before[:, :, 1::2], rtol=0, atol=1e-8)
    value = before[:, :, ::2].mean(-2)
    return value - value[:, base.BASE_COUNT]


def forecast(a):
    e, r, q = source.BITS.T
    first = np.broadcast_to(np.where(e == r, 0.8, 0.2), (*a.shape, 8))
    added = gate.combine(a[..., None], e, r, q)
    corrupt = gate.combine(a[..., None], e, r, 1 - q)
    restored = gate.combine(a[..., None], e, r, 1 - (1 - q))
    return np.stack([first, added, corrupt, restored], -2)


def fit(views, train, logodds):
    mass, success = train
    learned = {}
    sources = []
    raw = views[base.NAMES.index("raw")]
    counts = raw[..., 12:14]
    for name, z in zip(NAMES[:-1], [*views[:6], counts], strict=True):
        x = initial(z)
        if name == "counts":
            np.testing.assert_array_equal(
                x,
                np.broadcast_to(np.stack((base.K, base.N - base.K), -1) / 16, x.shape),
            )
        h = gate.fit(
            x[:, TRAIN].reshape(-1, x.shape[-1]),
            np.tile(mass / 3, 3),
            np.tile(success, 3),
            logodds,
        )
        a = gate.accuracy(x, 0.25 * base.D, h)
        assert np.all(a[:, base.N == 0] == 0.7)
        learned[name] = h
        sources.append(a)
    zero = np.zeros_like(initial(views[0]))
    sources.append(gate.accuracy(zero, 0.25 * base.D, learned["hidden"]))
    a = np.stack(sources)
    np.testing.assert_array_equal(a[-1], 0.7)
    return learned, a, forecast(a)


def evaluate(pred, mass, target, parent, previous):
    cells = []
    for index, prior in enumerate(previous["cells"]):
        d = base.LAWS.index(prior["law"])
        n = prior["n"]
        take = np.flatnonzero((base.D == d) & (base.N == n))
        ref = parent[prior["law"]][str(n)]
        scores = {}
        for name, p in zip(NAMES, pred, strict=True):
            t = base.metrics(p[:, :, take], mass[take], target[take], source.BITS)
            assert t["decompositionError"] < 1e-12
            np.testing.assert_allclose(
                t["irreducible"], [0.16, ref["risk"]["bayes"]], atol=1e-12, rtol=0
            )
            assert abs(t["brier"][0] - 0.16) < 1e-12
            scores[name] = t
        assert abs(scores["off"]["brier"][1] - ref["risk"]["unknown"]) < 1e-12
        current = scores["hidden"]
        after = current["brier"][1]
        gain = prior["scores"]["hidden"]["brier"][1] - after
        improve = gain > 0 and after < min(
            current["brier"][0], scores["off"]["brier"][1]
        )
        transitions = all(
            not c[k] for c in current["conflicts"].values() for k in ("missed", "false")
        )
        better = {k: after < t["brier"][1] for k, t in scores.items() if k != "hidden"}
        cells.append(
            {
                "law": prior["law"],
                "n": n,
                "gain": gain,
                "improved": improve,
                "transition": transitions,
                "betterThan": better,
                "pass": improve and transitions and all(better.values()),
                "scores": scores,
            }
        )
    return {
        "cells": cells,
        **{k: all(c[k] for c in cells) for k in ("improved", "transition", "pass")},
    }


def save(doc, forecasts):
    dest = source.ROOT / f"rtm-autoresearch-{doc['run']}-confirmation-source-gate.json"
    doc["raw"] = base.run.read.write_arrays(
        dest.with_suffix(".npz"),
        run=doc["run"],
        registration=REG,
        names=NAMES,
        keys=source.KEYS,
        bits=source.BITS,
        **forecasts,
    )
    for key in ("pass", "improved", "transition"):
        doc[key] = all(doc[n][key] for n in base.READS)
    data = (
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    if not dest.exists():
        with dest.open("x") as fp:
            fp.write(data)
    assert dest.read_text() == data
    print(base.run.read.sha(dest))


@torch.no_grad()
def report():
    sha = base.run.read.sha
    assert (
        sha(sym.archive(5611)) == PRIOR
        and sha(source.DEST) == base.run.LOCK
        and sha(source.ref.DEST) == source.LOCK
    )
    prior = json.loads(sym.archive(5611).read_text())
    parent = json.loads(source.ref.DEST.read_text())
    mass, target = base.truth(parent)
    train = training(parent)
    docs = [
        {
            "run": i,
            "registration": REG,
            "prior": PRIOR,
            "reference": source.LOCK,
            "training": {
                "keys": np.array(source.KEYS)[TRAIN].tolist(),
                "mass": train[0].tolist(),
                "success": train[1].tolist(),
            },
            "axes": {
                "accuracy": "arm writer rotation key",
                "prediction": "arm writer rotation key stage observation",
            },
        }
        for i in (5612, 5613)
    ]
    raw = [{}, {}]
    for name in base.READS:
        trials = list(base.trials(name))
        for i, doc in enumerate(docs):
            heads, acc, p = zip(*(fit(x, train, bool(i)) for x in trials), strict=True)
            pred = np.stack(p, axis=1)
            raw[i][name + "_accuracy"] = np.stack(acc, axis=1)
            raw[i][name + "_prediction"] = pred
            doc[name] = {
                "heads": list(heads),
                **evaluate(pred, mass, target, parent, prior[name]),
            }
    for doc, values in zip(docs, raw, strict=True):
        save(doc, values)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    report()
