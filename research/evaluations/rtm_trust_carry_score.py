"""R1269. Conditional evaluation of precomputed carryover loss moments."""

import argparse
import json

import numpy as np
import rtm_trust_carry as study
import torch

parent = study.parent
bounds = study.study.bounds
seal, b, score = parent.seal, parent.b, parent.score


def loss(m, y):
    assert m.shape == (*y.shape, 2) and np.isin(y, [0, 1]).all()
    u, v = m[..., 0], m[..., 1]
    assert u.min() >= -1e-12 and u.max() <= 1 + 1e-12
    assert (v + 1e-12 >= u**2).all() and (v <= u + 1e-12).all()
    return v - 2 * u * y + y**2


def evaluate(items, phase, legacy, add, raw, shift, weights, counts):
    assert set(shift) == set(study.RATES)
    return compare_policies(items, phase, legacy, add, raw, shift, weights, counts)


def compare_policies(items, phase, legacy, add, raw, shift, weights, counts):
    assert set(study.RATES) <= set(shift) == set(weights)
    valid = np.array([e["matched"] for e in items], bool)
    assert valid.shape == (4, 32) and (valid.reshape(4, 2, 16).sum(2) == 8).all()

    def take(x):
        return x[valid].reshape(4, 2, 8, 64)

    phase = take(phase)
    assert (phase[:, 1] == 0).all()
    novel = np.array([e["data"]["novel"] for e in items], bool).reshape(4, 32, -1)[
        ..., 0
    ][valid]
    assert novel.any() and not novel.all()
    refs = dict(legacy)
    for m in parent.MODES:
        for k in ("off", *bounds.REFERENCE):
            label = m if k == "off" else m + "_" + k
            refs[label] = add[label]
    assert len(refs) == 29
    for name, x in shift.items():
        for k in ("off", *bounds.REFERENCE):
            refs[name + "_" + k] = x[k]
    assert len(refs) == 29 + 4 * len(shift)
    best = min(refs, key=lambda k: refs[k][valid].mean())
    full = np.ones_like(phase, bool)
    rows = {}
    for name, x in shift.items():
        models = {}
        for k in seal.MODELS:
            candidate = x[k]
            cost = refs | {
                "B_" + k: raw[k],
                **{m + "_" + k: add[m + "_" + k] for m in parent.MODES},
            }
            if name != "reset":
                cost["reset_" + k] = shift["reset"][k]
            vs = {
                n: score.compare(take(v - candidate), full, counts)
                for n, v in cost.items()
            }
            delta = x["off"] - candidate
            diff = take(delta)
            by = {
                n: score.compare(diff, phase == j, counts)
                for j, n in enumerate(score.NAMES)
            }
            safety = {
                "dynamic": float(diff[:, 0].mean()),
                "stable": float(diff[:, 1].mean()),
                "novel": float(diff.reshape(64, 64)[novel].mean()),
                "mismatch": float(delta[~valid].mean()),
            }
            ok = (
                all(score.better(v) for v in vs.values())
                and min(safety.values()) >= 0
                and by["changedRule"]["bounds"][0] > 0
                and all(by[n]["gain"] >= 0 for n in score.NAMES[2:])
            )
            models[k] = {
                "brier": float(candidate[valid].mean()),
                "vs": vs,
                "phases": by,
                "safety": safety,
                "pass": bool(ok),
            }
        rows[name] = {"models": models, "finalD": float(weights[name][..., -1].mean())}
    return {
        "best": best,
        "direct": {k: float(v[valid].mean()) for k, v in refs.items()},
        "rows": rows,
    }


def report(key):
    doc = b.fresh.read(study.PATH)
    assert study.digest(doc) == key
    items, raw, arms, q = study.sources()
    assert doc == study.forecasts(q, raw, arms)
    prior = json.loads((study.root / "rtm-autoresearch-1044-trial.json").read_bytes())
    assert prior["commitment"] == bounds.LOCK
    pairs = []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        proof = prior["outcomes"][str(v)]
        archive = b.fresh.read(path)
        assert archive["publication"] == proof["publication"] == bounds.HEAD
        assert seal.sha(path) == proof["sha256"]
        pairs.append(parent.trial.decode(v, item, archive, prior["commitment"]))
    counts = score.draws()
    panels = {}
    for name, i in (("usual", 0), ("shifted", 4)):
        sl = slice(i, i + 4)
        y, phase = map(np.stack, zip(*pairs[sl], strict=True))
        legacy = {
            k: (np.array([e["predictions"][k] for e in items[sl]]) - y) ** 2
            for k in items[0]["predictions"]
        }
        add = {k: (v[sl] - y) ** 2 for k, v in arms.items()}
        old = {k: (v[sl] - y) ** 2 for k, v in raw.items()}
        shift = {
            n: {k: loss(np.asarray(z)[sl], y) for k, z in row["outputs"].items()}
            for n, row in doc["rows"].items()
        }
        weights = {n: np.array(row["weights"])[sl] for n, row in doc["rows"].items()}
        np.testing.assert_allclose(shift["reset"]["off"], add["M"], rtol=0, atol=1e-10)
        panels[name] = evaluate(
            items[sl], phase, legacy, add, old, shift, weights, counts
        )
    decisions = {
        m: all(p["rows"]["partial"]["models"][m]["pass"] for p in panels.values())
        for m in seal.MODELS
    }
    return {
        "run": 1269,
        "source": key,
        "eligible": False,
        "newTargets": 0,
        "primary": "partial_olmo-1b",
        "panels": panels,
        "criteria": decisions,
        "pass": all(decisions.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    b.decoder.print_report(report(parser.parse_args().predictions))
