"""R3665–3672. Attribute reread gains and cost on late corrected and unchanged paths."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_replication_checks as checks
import torch

trial = checks.trial
seal = trial.seal
SEEDS = (367201, 367202)
STATES = ("corrected", "confirmed")
TAGS = ("internal", "direct", "difference", "updatedGap")


def effects(doc, y, t):
    shared = seal.common(doc)
    target = y[:, None]
    clock = doc["steps"]
    use = (clock[:, 6] > clock[:, 5] + 2)[:, None, None] & (
        np.arange(64) >= clock[:, 6, None, None]
    )
    changed = ((doc["flips"] >> 5) & 1).astype(bool)[..., None]
    events = np.stack([use & changed, use & ~changed])
    assert not (events[0] & events[1]).any()
    np.testing.assert_array_equal(events.sum(0), np.broadcast_to(use, events.shape[1:]))
    gains = np.zeros((4, 256, 9, 64))
    for seed in range(5):
        hold = seal.held(doc, t, seed)
        after = seal.forecasts(doc, t, seed, shared)[:2]
        assert not np.where(use, 0, hold - after).any()
        old = (hold - target) ** 2
        updated = (after - target) ** 2
        i, d = old - updated
        gains += np.stack([i, d, i - d, updated[1] - updated[0]]) / 5
    # Independently integrate over training-order moments of the two fixed rates.
    ab = doc["ab"][t]
    delta = doc["two"][t] - ab

    def cost(key):
        rate = doc[key][:, :2, t]
        return (
            (ab - target) ** 2
            + 2 * (ab - target) * delta * rate.mean(0)[..., None]
            + delta**2 * (rate**2).mean(0)[..., None]
        )

    a, b = cost("initial"), cost("last")
    i, d = a - b
    ref = np.stack([i, d, i - d, b[1] - b[0]])
    err = abs((ref - gains) * use).max()
    assert err < 2e-15
    return (gains[None] * events[:, None]).mean(-1), events.mean(-1), float(err)


def evaluate(doc, y):
    values = []
    for t in range(2):
        gain, mass, error = effects(doc, y, t)
        rows = []
        for h in range(0, 256, 32):
            sl = slice(h, h + 32)
            x = doc["error"][t, sl]
            g = gain.reshape(8, 256, 9)[:, sl]
            w = doc["prob"][t, sl]
            paired = trial.joint.group(x, g, w).T
            np.testing.assert_allclose(
                paired, checks.previous.pairs(x, g), atol=1e-15, rtol=0
            )
            np.testing.assert_allclose(
                paired.mean(0), (g * w).sum((1, 2)) / 32, atol=1e-15, rtol=0
            )
            rows.append(paired)
        exposure = (mass * doc["prob"][t]).sum(-1).reshape(2, 2, 128).mean(-1).T
        assert exposure.min() > 0 and exposure.max() <= 0.5
        values.append((np.concatenate(rows).reshape(2, 128, 8), exposure, error))
    return (
        np.concatenate([v[0] for v in values], -1),
        np.stack([v[1] for v in values], 1),
        max(v[2] for v in values),
    )


def aggregate(results):
    assert len(results) == 4
    series, masses, errors = zip(*results, strict=True)
    data = np.stack(series)
    assert data.shape == (4, 2, 128, 16)
    draws = []
    mu = []
    labels = []
    exposure = {}
    for j, env in enumerate(("usual", "shifted")):
        x = data[:, j].reshape(512, 16)
        ns = np.random.default_rng(SEEDS[j]).multinomial(32, [1 / 32] * 32, (20000, 16))
        boot = ns.reshape(20000, 512) @ x / 512
        np.testing.assert_allclose(
            boot,
            sum(ns[:, k] @ g for k, g in enumerate(np.split(x, 16))) / 512,
            atol=1e-15,
            rtol=0,
        )
        draws.append(boot)
        mu.extend(x.mean(0))
        for t, s in enumerate(seal.SCHEDULES):
            for c, state in enumerate(STATES):
                prefix = f"{env}/{s}/{state}"
                labels.extend(prefix + "/" + k for k in TAGS)
                exposure[prefix] = float(np.mean([m[j, t, c] for m in masses]))
    mat = np.column_stack(draws)
    point = np.array(mu)
    assert mat.shape == (20000, 32) and len(set(labels)) == 32
    critical, lo = trial.joint.simultaneous.simultaneous(point, mat)
    se = mat.std(0, ddof=1)
    tests = {
        k: {
            "mean": float(point[i]),
            "se": float(se[i]),
            "lower": None if lo is None else float(lo[i]),
            "panels": data.mean(2).reshape(4, 32)[:, i].tolist(),
        }
        for i, k in enumerate(labels)
    }
    corrected = [
        v["lower"]
        for k, v in tests.items()
        if "/corrected/" in k and k.split("/")[-1] in ("internal", "difference")
    ]
    unchanged = [
        v["mean"] for k, v in tests.items() if k.endswith("confirmed/internal")
    ]
    assert len(corrected) == 8 and len(unchanged) == 4
    return {
        "tests": tests,
        "exposure": exposure,
        "maxError": max(errors),
        "critical": critical,
        "pass": lo is not None and min(corrected) > 0 and min(unchanged) >= 0,
        "positive": None if lo is None else int((lo > 0).sum()),
    }


def report():
    entries, key, docs = seal.load()
    head, sources, panels = trial.outcomes(entries, key)
    manifest = json.loads(seal.SEAL.read_text())
    assert tuple(manifest["secondarySeeds"]) == SEEDS and manifest["heldOrder"] == [
        "internal",
        "direct",
    ]
    results = [evaluate(doc, p[0]) for doc, p in zip(docs, panels, strict=True)]
    return {
        "run": 3672,
        "seal": key,
        "publication": head,
        "sources": sources,
        "draws": 20000,
        "seeds": SEEDS,
        **aggregate(results),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    if p.parse_args().check:
        doc, y = checks.historical()
        mock = aggregate([evaluate(doc, y)] * 4)
        print("paired hold checks", mock["maxError"])
    else:
        print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
