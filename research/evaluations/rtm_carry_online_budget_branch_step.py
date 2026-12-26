"""R5038. Test disjoint-branch movement limits on paired held repeats."""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_magnitude_ceiling as trial

mag = trial.mag
t = mag.t
paired = trial.prev.paired
REG = "23c2acb5722c496455121300ac47a2ed944ae869"


def load(which, folder, keys):
    if which == "two":
        old, b, c, files = paired.game.load(t.ROOT)
        assert old == keys
        labels, _, B, C = paired.arrays(keys, b, c)
        return labels, B, C, files
    extra = which == "magnitude"
    paths = [mag.path(n, folder) if extra else mag.base.path(n) for n in range(8)]
    groups = mag.GROUPS if extra else mag.s.GROUPS
    names = [
        f"{m}/{a}/{r}/{g}/{k}/{l}"
        for r in t.MODES
        for g in groups
        for a in t.ARMS
        for m in t.METHODS
        for k in ("00", "01", "10", "11")
        for l in mag.base.ACTIONS
    ]
    assert len(set(names)) == len(names)

    def flat(x):
        return (
            x.transpose(0, 3, 1, 2, 4, 5, 6, 7)
            .reshape(2, 4, 24, -1)
            .transpose(1, 0, 2, 3)
            .reshape(4, 48, -1)
        )

    data = []
    files = []
    for i, path in enumerate(paths):
        with np.load(path) as z:
            assert tuple(z["groups"]) == groups and z["keys"].tolist() == keys
            assert (
                tuple(z["actions"]) == mag.base.ACTIONS
                and tuple(z["methods"]) == t.METHODS
            )
            assert tuple(z["arms"]) == t.ARMS and tuple(z["modes"]) == t.MODES
            assert z["error"] < 1e-14 and z["prefix"] < 1e-8
            if extra:
                assert (
                    str(z["source"]) == t.sha(mag.base.path(i)) and z["restore"] < 1e-14
                )
            files.append(t.sha(path))
            data.append((z["b"], z["c"]))
    if not extra:
        assert (
            files == json.loads(t.path("5028-causal-ceiling.json").read_text())["files"]
        )
    b, c = [flat(np.stack(x)) for x in zip(*data, strict=True)]
    assert b.shape == c.shape == (4, 48, len(names)) and c.min() >= 0
    return names, b, c, files


def group(k):
    return tuple(k.split("/")[3:-2])


def direction(plan):
    weights = {k: F(x) for k, x in plan["direction"].items()}
    mass = {}
    for k, x in weights.items():
        mass[group(k)] = mass.get(group(k), F(0)) + x
    assert sum(mass.values()) == 1 and min(mass.values()) > 0
    return weights, mass


def terms(plan, b, c, index, off=False):
    weights, mass = direction(plan)
    length = b.shape[1]
    slopes = [F(0)] * length
    costs = [F(0)] * length
    for k, x in weights.items():
        m = mass[group(k)]
        if off and k.startswith("internal/"):
            k = "relationOff/" + k.split("/", 1)[1]
        j = index[k]
        for i in range(length):
            slopes[i] += x * sum(map(F, b[:, i, j])) / len(b)
            costs[i] += x * m * sum(map(F, c[:, i, j])) / len(c)
    return slopes, costs


def expand(plan, b, c, index, mask):
    if not F(plan["step"]):
        return F(0)
    _, mass = direction(plan)
    l, q = terms(plan, b, c, index)
    assert min(v for v, k in zip(l, mask, strict=True) if k) == F(plan["margin"]) > 0
    step = min(
        [1 / max(mass.values())]
        + [v / (2 * u) for v, u, k in zip(l, q, mask, strict=True) if k and u]
    )
    assert step >= F(plan["step"]) and all(step * m <= 1 for m in mass.values())
    assert all(v > u * step for v, u, k in zip(l, q, mask, strict=True) if k)
    return step


def score(plans, names, b, c, mask):
    index = {k: i for i, k in enumerate(names)}
    metrics = {"original": {}, "expanded": {}}
    for key, folds in plans.items():
        for i, rec in enumerate(folds):
            assert (
                rec["held"] == i
                and i not in rec["train"]
                and len(set(rec["train"])) == 3
            )
            train = rec["train"]
            rec["expanded"] = str(expand(rec, b[train], c[train], index, mask))
        for off in (False, True) if key.startswith("internal/") else (False,):
            label = "off/" + key if off else key
            tests = [
                terms(rec, b[i : i + 1], c[i : i + 1], index, off)
                for i, rec in enumerate(folds)
            ]
            for which, field in (("original", "step"), ("expanded", "expanded")):
                bounds = []
                for rec, (l, q) in zip(folds, tests, strict=True):
                    step = F(rec[field])
                    bounds.append(
                        (
                            [step * (x - step * y) for x, y in zip(l, q, strict=True)],
                            [step * x for x in l],
                        )
                    )
                metrics[which][label] = paired.stats(bounds, mask)
    return metrics


def run(which, ref, folder):
    keys = ref["keys"]
    mask = np.array([not k.endswith("/all") for k in keys])
    guard = [k for k, m in zip(keys, mask, strict=True) if m]
    labels, B, C, files = load(which, folder, [k.split("/", 1)[1] for k in keys[:24]])
    if which == "two":
        plans = ref["plans"]
    else:
        sets = dict(paired.sets(labels))
        plans = {k: [] for k in sets}
        used = sorted({j for v in sets.values() for j in v})
        for held in range(4):
            train = [j for j in range(4) if j != held]
            coeff = []
            for src in (B, C):
                block = src[train][:, mask]
                coeff.append(
                    {
                        j: [sum(map(F, x)) / 3 for x in block[:, :, j].T]
                        for j in used
                        if C[train, :, j][:, mask].max() > 0
                    }
                )
            for k, cols in sets.items():
                rec = paired.fit(cols, *coeff, labels, guard)
                plans[k].append({"held": held, "train": train, **rec})
    metrics = score(plans, labels, B, C, mask)
    if which == "two":
        for name, row in ref["scores"].items():
            q = metrics["original"][name]
            assert (
                q["upper"] == row["upper"]
                and (np.array(q["lower"]) >= row["lower"]).all()
            )
            for n, p in enumerate(plans[name.removeprefix("off/")]):
                assert p["train"] == [i for i in range(4) if i != n]
            raw = [
                paired.evaluate(p, labels, B[n], C[n], name.startswith("off/"))
                for n, p in enumerate(plans[name.removeprefix("off/")])
            ]
            assert paired.stats(raw, mask) == row
    results = {}
    for k in ref["results"]:
        controls = ["side", "off/" + k] + [
            m + "/" + k.split("/", 1)[1] for m in paired.finite.EXTRA[1:]
        ]
        values = metrics["expanded"]
        lower = np.array(values[k]["lower"])
        wins = {
            name: int((lower[~mask] > np.array(values[name]["upper"])[~mask]).sum())
            for name in controls
        }
        wins["F"] = int((lower[~mask] > np.array(ref["fixed"])[~mask]).sum())
        results[k] = {
            "wins": wins,
            "pass": bool((lower[mask] >= 0).all() and min(wins.values()) == 8),
            "originalMeanLower": float(
                np.mean(np.array(metrics["original"][k]["lower"])[~mask])
            ),
            "expandedMeanLower": float(np.mean(lower[~mask])),
        }
    return {"sources": files, "plans": plans, "scores": metrics, "results": results}


def report(folder):
    p = t.path("5017-paired-guards.json")
    assert (
        t.sha(p) == trial.prev.LOCK
        and t.sha(t.path("5028-causal-ceiling.json")) == mag.LOCK
    )
    ref = json.loads(p.read_text())
    assert ref["source"] == t.sha(t.path("5014-sign-bound.json"))
    return {
        "run": 5038,
        "registration": REG,
        "keys": ref["keys"],
        "source": trial.prev.LOCK,
        "trials": {k: run(k, ref, folder) for k in ("two", "six", "magnitude")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, default=t.ROOT)
    if not __debug__:
        parser.error("Assertions required")
    assert paired.test()
    print(
        json.dumps(
            report(parser.parse_args().folder),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
