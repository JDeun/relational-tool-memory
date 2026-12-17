"""R1711. Score expected losses on the same histories across contamination rates."""

import json
import sys

import numpy as np
import rtm_trust_cause_reply_full_score as previous
import rtm_trust_cause_reply_noise as trial
import torch

seal, score = trial.seal, previous.prior.score
REF = "e2fee5ee2a84248e22d7f7b67b29ef42a1c0e8c92447d5e34acb20cab25c2777"
RATES = (0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 1.0)


def name(rate):
    return f"noise_{rate:g}"


def expected(p, y, rate):
    assert 0 <= rate <= 1 and p.shape == (2, *y.shape)
    return (1 - rate) * (p[0] - y) ** 2 + rate * (p[1] - y) ** 2


def read(lock):
    assert seal.sha(trial.PATH) == lock
    doc = trial.prepare()
    with np.load(trial.PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    values = {name(r): doc["tool"][:, i] for i, r in enumerate(trial.RATES)}
    with np.load(trial.full.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == trial.full.LOCK
        v = f["tool"]
        values.update({k: v[:, i] for i, k in enumerate(trial.full.ARMS)})
    np.testing.assert_array_equal(values[name(0)], values["no_relation"])
    return values


def panels(lock):
    values = read(lock)
    items, _, key = seal.load()
    path = seal.root / "rtm-autoresearch-1708-full.json"
    assert seal.sha(path) == REF
    ref = json.loads(path.read_bytes())
    assert ref["source"] == trial.LOCK and ref["archive"] == key
    path = seal.root / "rtm-autoresearch-1116-timing.json"
    assert seal.sha(path) == previous.old.REF
    targets = json.loads(path.read_bytes())["outcomes"]
    counts = previous.old.earlier.score.draws()
    for label, start in (("usual", 0), ("shifted", 4)):
        sl = slice(start, start + 4)
        rows = items[sl]
        data = []
        for item in rows:
            v = item["version"]
            path = seal.target(v)
            assert seal.sha(path) == targets[str(v)]["sha256"]
            data.append(
                previous.old.earlier.decode(v, item, seal.b.fresh.read(path), key)
            )
        y, phase = map(np.stack, zip(*data, strict=True))
        valid = np.array([e["matched"] for e in rows], bool)
        assert (valid.reshape(4, 2, 16).sum(2) == 8).all()
        p = {k: v[:, sl] for k, v in values.items()}
        old = ref["panels"][label]
        for k in trial.full.ARMS:
            for i, condition in enumerate(("original", "flipped")):
                assert (
                    abs(expected(p[k], y, i)[valid].mean() - old[condition]["brier"][k])
                    < 1e-12
                )
            assert (
                abs(
                    expected(p[k], y, 0.5)[valid].mean()
                    - old["equal"]["full_" + k]["brier"]
                )
                < 1e-12
            )
        novel = np.array([e["data"]["novel"] for e in rows], bool).reshape(4, 32, -1)[
            ..., 0
        ]
        yield label, key, p, y, phase, valid, novel, counts


def evaluate(p, y, phase, valid, novel, counts, rate, primary="internal"):
    def take(x):
        return x[valid].reshape(4, 2, 8, 64)

    ph = take(phase)
    full = np.ones_like(ph, bool)
    stable = np.broadcast_to(np.array([False, True])[None, :, None, None], ph.shape)
    masks = {
        "stable": stable,
        "dynamic": ~stable,
        "novel": take(np.broadcast_to(novel[..., None], y.shape)),
    }
    masks.update({k: ph == i for i, k in enumerate(score.NAMES)})
    losses = {k: expected(v, y, rate) for k, v in p.items()}
    vs = {
        k: score.compare(take(v - losses[primary]), full, counts)
        for k, v in losses.items()
        if k != primary
    }
    diff = losses["no_relation"] - losses[primary]
    groups = {k: score.compare(take(diff), m, counts) for k, m in masks.items()}
    mismatch = float(diff[~valid].mean())
    ok = (
        all(score.better(v) for v in vs.values())
        and mismatch >= 0
        and groups["changedRule"]["bounds"][0] > 0
        and all(
            v["n"] > 0 and v["gain"] >= 0
            for k, v in groups.items()
            if k != "unaffected"
        )
    )
    return {
        "brier": {k: float(v[valid].mean()) for k, v in losses.items()},
        "vs": vs,
        "groups": groups,
        "mismatch": mismatch,
        "pass": bool(ok),
    }


def report(lock):
    results = {}
    for label, key, *args in panels(lock):
        results[label] = {f"{r:g}": evaluate(*args, r) for r in RATES}
    return {
        "run": 1711,
        "source": lock,
        "archive": key,
        "newTargets": 0,
        "primary": "internal",
        "primaryControl": name(trial.PRIMARY),
        "panels": results,
        "pass": all(row["pass"] for v in results.values() for row in v.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    seal.b.decoder.print_report(report(sys.argv[1]))
