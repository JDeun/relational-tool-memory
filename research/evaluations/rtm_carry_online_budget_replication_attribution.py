"""R3673-3680. Rerun the matched-mean reliance diagnostic on cause changes."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_replication_checks as checks
import torch

trial = checks.trial
seal = checks.seal
NAMES = ("internal", "direct", "relationOff")
INDEX = [seal.NAMES.index(x) for x in NAMES]
LABELS = (*NAMES, "overDirect", "overRelationOff")
SEEDS = (368001, 368002)


def moments(doc, y):
    shared = seal.common(doc)
    results = []
    for t in range(2):
        ab = doc["ab"][t]
        delta = doc["two"][t] - ab
        u = y[:, None] - ab
        terms = [(delta**2).mean(-1), (u * delta).mean(-1)]
        for seed in range(5):
            z = seal.forecasts(doc, t, seed, shared)[INDEX] - ab
            terms.extend((z * delta).mean(-1))
            terms.extend(((2 * u - z) * z).mean(-1))
        g = np.stack(terms)
        assert g.shape == (32, 256, 9)
        blocks = []
        for h in range(0, 256, 32):
            sl = slice(h, h + 32)
            x = doc["error"][t, sl]
            w = doc["prob"][t, sl]
            block = g[:, sl]
            jack = trial.joint.group(x, block, w).T
            np.testing.assert_allclose(
                jack, checks.previous.pairs(x, block), atol=1e-14, rtol=0
            )
            np.testing.assert_allclose(
                jack.mean(0), (block * w).sum((1, 2)) / 32, atol=1e-15, rtol=0
            )
            blocks.append(jack)
        results.append(np.concatenate(blocks).reshape(2, 128, 32))
    return np.stack(results, 2)


def split(x):
    assert x.shape[-2:] == (2, 32)
    a = x[..., 0, None, None]
    b = x[..., 1, None, None]
    values = x[..., 2:].reshape(*x.shape[:-1], 5, 2, 3)
    rate = values[..., 0, :] / a
    fixed = rate * (2 * b - rate * a)
    actual = values[..., 1, :]
    local = (actual - fixed).mean(-2)
    return (
        np.concatenate((local, local[..., :1] - local[..., 1:]), -1),
        rate,
        fixed,
        actual,
    )


def verify(panels, j, rate, fixed, actual):
    # Compare the two contributions with literal squared losses on individual paths.
    scores = np.zeros((2, 2, 5, 3))
    for doc, y in panels:
        shared = seal.common(doc)
        sl = slice(j * 128, (j + 1) * 128)
        for t in range(2):
            start = doc["ab"][t, sl]
            delta = doc["two"][t, sl] - start
            target = y[sl, None]
            weights = doc["prob"][t, sl]
            for seed in range(5):
                adapted = seal.forecasts(doc, t, seed, shared)[INDEX, sl]
                flat = start + rate[t, seed, :, None, None, None] * delta
                raw = (start - target) ** 2 - (np.stack((flat, adapted)) - target) ** 2
                scores[:, t, seed] += (raw.mean(-1) * weights).sum((-2, -1)) / 512
    err = float(abs(scores - np.stack([fixed, actual])).max())
    assert err < 1e-15
    return err


def aggregate(panels, reference=None):
    assert len(panels) == 4
    stats = np.stack([moments(*p) for p in panels])
    labels, points, draws, rows, errors = [], [], [], {}, []
    good = True
    for j, env in enumerate(("usual", "shifted")):
        x = stats[:, j].reshape(512, 2, 32)
        avg = x.mean(0)
        assert avg[:, 0].min() > 0
        point, rate, fixed, actual = split(avg)
        assert rate.min() >= -1e-10 and rate.max() <= 1 + 1e-10
        errors.append(verify(panels, j, rate, fixed, actual))
        ns = np.random.default_rng(SEEDS[j]).multinomial(32, [1 / 32] * 32, (20000, 16))
        samples = (ns.reshape(20000, 512) @ x.reshape(512, 64)).reshape(
            20000, 2, 32
        ) / 512
        good = good and bool(samples[..., 0].min() > 0)
        if good:
            draws.append(split(samples)[0].reshape(20000, 10))
        points.extend(point.ravel())
        for t, s in enumerate(seal.SCHEDULES):
            k = f"{env}/{s}"
            labels.extend(k + "/" + name for name in LABELS)
            rows[k] = {}
            for m, name in enumerate(NAMES):
                gain = actual[t, :, m].mean()
                if reference is not None:
                    r = reference["rows"][k + "/all"]
                    assert abs(gain - (r[name] - r["within"])) < 1e-15
                rows[k][name] = {
                    "rates": rate[t, :, m].tolist(),
                    "fixed": float(fixed[t, :, m].mean()),
                    "actual": float(gain),
                }
                assert abs(gain - rows[k][name]["fixed"] - point[t, m]) < 1e-15
    mu = np.array(points)
    assert len(set(labels)) == len(mu) == 20
    critical = lo = sd = None
    if good:
        mat = np.column_stack(draws)
        assert mat.shape == (20000, 20)
        critical, lo = trial.joint.simultaneous.simultaneous(mu, mat)
        sd = mat.std(0, ddof=1)
        if lo is not None:
            z = np.percentile(np.max((mat - mu) / sd, axis=1), 95)
            np.testing.assert_allclose(lo, mu - z * sd, atol=1e-15, rtol=0)
    tests = {
        k: {
            "mean": float(mu[i]),
            "se": None if sd is None else float(sd[i]),
            "lower": None if lo is None else float(lo[i]),
        }
        for i, k in enumerate(labels)
    }
    return {
        "tests": tests,
        "rows": rows,
        "maxError": max(errors),
        "positiveDenominators": good,
        "critical": critical,
        "positive": None if lo is None else int((lo > 0).sum()),
        "pass": lo is not None and bool((lo.reshape(4, 5)[:, [0, 3, 4]] > 0).all()),
    }


def report():
    entries, key, docs = seal.load()
    head, sources, outcomes = trial.outcomes(entries, key)
    ref = json.loads(checks.PATH.read_text())
    assert ref["seal"] == key and ref["publication"] == head
    assert ref["sources"] == {str(k): v for k, v in sources.items()}
    panels = [(doc, p[0]) for doc, p in zip(docs, outcomes, strict=True)]
    return {
        "run": 3680,
        "registration": "3fb95281",
        "seal": key,
        "publication": head,
        "sources": sources,
        "seeds": SEEDS,
        "draws": 20000,
        **aggregate(panels, ref),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        old = aggregate([checks.historical()] * 4)
        print("R3456 decomposition error", old["maxError"], old["positiveDenominators"])
    else:
        print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
