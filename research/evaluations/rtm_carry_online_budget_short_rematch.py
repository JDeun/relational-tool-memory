"""R4677-4684. Delete a pair and recompute random matching without new calls."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_short_trial as trial
import torch

REGISTER = "d492326271e67ff78e6e36d559d641f628364c31"
MAIN = trial.seal.panels.ROOT / "rtm-autoresearch-4540-short-trial.json"
LOCK = "2fd3e3840231dfd8d274cf47527d0353368c3fc55bd0830f2431016d2d5fa8c7"
PARTS = ("all", "fault", "returnedFault")
CONTROLS = ("first", "direct", "relationOff", "F")
LEFT, RIGHT = np.triu_indices(32, 1)
W = trial.score.joint.data.a.W


def allocation(e):
    # Unnormalised expected allocation on the first member of each pair.
    odds = (1 + np.sign(e[:, None, :, None] - e[None, :, None, :])) / 2
    odds[np.arange(len(e)), np.arange(len(e))] = 0
    return (odds @ W) * W


def erase(e, w, x):
    assert e.shape == w.shape == (32, 9) and x.shape[:2] == e.shape
    pair = allocation(e)
    np.testing.assert_allclose(pair.sum(1) / 31, w, rtol=0, atol=1e-14)
    z = x.reshape(32, 9, -1)
    sides = np.einsum("ijp,ipm->ijm", pair, z)
    incident = sides.sum(1) + sides.sum(0)
    sums = sides.sum((0, 1))
    revised = (
        sums
        - incident[LEFT]
        - incident[RIGHT]
        + sides[LEFT, RIGHT]
        + sides[RIGHT, LEFT]
    ) / 29
    by_history = (w[..., None] * z).sum(1)
    fixed = by_history.sum(0) - by_history[LEFT] - by_history[RIGHT]
    return np.stack([revised, fixed]).reshape(2, 496, *x.shape[2:])


def verify():
    rng = np.random.default_rng(468401)
    e = rng.integers(0, 7, (32, 9))
    x = rng.uniform(-1, 1, (32, 9, 4))
    worst = 0.0
    for err in (e, e * 0):
        w = allocation(err).sum(1) / 31
        actual = erase(err, w, x)
        for k, (a, b) in enumerate(zip(LEFT, RIGHT, strict=True)):
            use = np.delete(np.arange(32), [a, b])
            q = err[use]
            # Independently sum path probabilities, counting exact ties by halves.
            d = q[:, None, :, None] - q[None, :, None, :]
            frac = (d > 0) + 0.5 * (d == 0)
            frac[np.arange(30), np.arange(30)] = 0.0
            mass = ((frac @ W) * W).sum(1) / 29
            assert abs(mass.sum() - 15) < 1e-12
            for j, m in enumerate((mass, w[use])):
                total = (m[..., None] * x[use]).sum((0, 1))
                worst = max(worst, float(abs(total - actual[j, k]).max()))
    assert worst < 1e-12
    return worst


def compute(doc, t, y, masks):
    sl = slice(128, None)
    raw = trial.score.independent(doc, t, y)[:, :, sl]
    w = doc["prob"][t, sl]
    e = doc["error"][t, sl]
    flags = np.stack([masks[k][sl] for k in PARTS], -1)
    count = flags.sum(1)
    idx = [trial.score.METHODS.index(k) for k in CONTROLS]
    # [history, path, part, candidate, comparator]
    contrast = np.einsum("cmhpt,htj->hpjcm", raw[:, :1] - raw[:, idx], flags)
    individual = (w[..., None, None, None] * contrast).sum(1)
    total = individual.sum(0)
    den = count.sum(0)
    full = total / den[:, None, None]
    removed = []
    for start in range(0, 128, 32):
        subset = slice(start, start + 32)
        block = erase(e[subset], w[subset], contrast[subset])
        rest = total - individual[subset].sum(0)
        size = den - count[start + LEFT] - count[start + RIGHT]
        assert size.min() > 0
        sub = (block + rest) / size[None, :, :, None, None]
        removed.append(sub - full)
    return full, np.concatenate(removed, axis=1)


def key(k):
    cohort, pair = divmod(int(k), 496)
    rep, block = divmod(cohort, 4)
    return {
        "repeat": rep + 1,
        "cohort": 4481 + 8 * rep + block,
        "histories": [int(LEFT[pair]), int(RIGHT[pair])],
    }


def summary(base, values, rep):
    # One row for each of the 16 x 496 possible omitted pairs.
    assert values.shape == (7936, 2) and base.shape == (2,)
    best = int(values.min(1).argmax())
    j = key(best)["repeat"] - 1
    return {
        "minimum": values.min(0).tolist(),
        "maximum": values.max(0).tolist(),
        "flips": ((values > 0) != (base > 0)).sum(0).tolist(),
        "bothPositive": int((values > 0).all(1).sum()),
        "bestMinimum": {
            **key(best),
            "all": values[best].tolist(),
            "repeatBefore": rep[j].tolist(),
            "repeatAfter": (rep[j] + 4 * (values[best] - base)).tolist(),
        },
    }


def report():
    assert trial.seal.sha(MAIN) == LOCK
    source = json.loads(MAIN.read_text())
    items, seal, docs = trial.seal.load()
    head, hashes, panels = trial.outcomes(items, seal)
    assert head == source["publication"] and seal == source["seal"]
    assert source["sources"] == {str(k): v for k, v in hashes.items()}
    raw = [
        [compute(d, t, *p) for d, p in zip(docs, panels, strict=True)] for t in range(2)
    ]
    reps = np.stack([[a for a, _ in r] for r in raw], axis=1)
    delta = np.stack([np.concatenate([d for _, d in r], axis=1) for r in raw], axis=2)
    assert delta.shape == (2, 7936, 2, 3, 3, 4)
    means = reps.mean(0)
    changes = means + delta / 4
    result = {}
    dif = 0.0
    for u, c in enumerate(trial.score.CANDIDATES):
        for j, part in enumerate(PARTS):
            for k, m in enumerate(CONTROLS):
                b = means[:, j, u, k]
                for t, s in enumerate(trial.score.SCHEDULES):
                    v = source["means"][f"shifted/{s}/{part}"][c]
                    dif = max(dif, abs(v["internal"] - v[m] - b[t]))
                row = {"original": b.tolist()}
                for a, label in enumerate(("rematched", "fixed")):
                    v = changes[a, :, :, j, u, k]
                    stats = summary(b, v, reps[:, :, j, u, k])
                    if part == "fault":
                        both = (v > 0).all(1)
                        overall = changes[a, :, :, 0, u, k]
                        stats["alsoBothOverall"] = int(
                            (both & (overall > 0).all(1)).sum()
                        )
                        stats["overallAtBestFault"] = overall[
                            v.min(1).argmax()
                        ].tolist()
                    row[label] = stats
                result[f"{c}/{part}/{m}"] = row
    assert dif < 1e-15
    return {
        "run": 4684,
        "registration": REGISTER,
        "primary": LOCK,
        "maxError": float(dif),
        "schedules": trial.score.SCHEDULES,
        "fixtureError": verify(),
        "rows": result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    if p.parse_args().check:
        print("two fixtures x 496 pairs", verify())
    else:
        print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
