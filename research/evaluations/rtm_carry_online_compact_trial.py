"""R2081. Assess loss of dependence without using target outcomes."""

import json
import sys
from contextlib import redirect_stdout
from time import perf_counter

import numpy as np
import rtm_carry_online_audit as audit
import torch
from rtm_carry_online_compact import compact

tree = audit.tree
LOCK = "6c26eba1cb5ad3c06b714a8fdd343cbfc27c0f55cfea9e8ca2a58e06234779f5"
PATH = audit.PATH.with_name("rtm-autoresearch-2081-compact.npz")
TIMES = PATH.with_name("rtm-autoresearch-2081-times.json")
LENGTHS = (8, 16, 32, 64)


def compare(p, truth):
    assert np.isfinite(p).all() and 0 <= p[..., 1, :].min() <= p[..., 1, :].max() <= 1
    diff = abs(p[..., 1, :] - truth[..., None, 1, :])
    results = {}
    for i, key in enumerate(("retain", "forget")):
        d = diff[:, :, i]
        results[key] = {
            "mean": float(np.mean(d)),
            "q99": float(np.quantile(d, 0.99)),
            "max": float(np.max(d)),
            "perHistory": d.mean((1, 2)).tolist(),
            "worst": np.unravel_index(int(np.argmax(d)), d.shape),
        }
        h, j, t = results[key]["worst"]
        results[key]["worst"] = [int(audit.GROUPS[h]), int(j), int(t)]
    return results


def collect(variants_spec):
    assert tree.sha(audit.PATH) == LOCK and tree.sha(tree.PATH) == audit.mix.LOCK
    with np.load(audit.PATH) as f:
        np.testing.assert_array_equal(f["groups"], audit.GROUPS)
        baseline = [f["short"][:, :, 0], *np.moveaxis(f["long"], 1, 0)]
        budget = int(f["stateBytes"])
    with np.load(tree.PATH) as f:
        slots = f["slots"]
    rng = np.random.default_rng(207901)
    outputs = {k: [] for k in LENGTHS}
    times = {k: [] for k in LENGTHS}
    sizes = set()
    for g, (args, bits) in enumerate(tree.prior.trial.trial.histories()):
        if g not in audit.GROUPS:
            continue
        original = bits[np.arange(8), slots[g]].astype(int)
        for k in LENGTHS:
            if k == 8:
                cases = [
                    (args, slots[g], original ^ audit.mix.MASKS[mask], verified)
                    for mask, verified in (
                        (0, None),
                        (85, None),
                        (255, None),
                        (85, (2, original[2])),
                    )
                ]
            else:
                params, picks, read = audit.extend(args, slots[g], original, k, rng)
                cases = [
                    (params, picks, read, None),
                    (params, picks, read ^ (np.arange(k) == k - 1), None),
                ]
            group = []
            for case in cases:
                variants = []
                for options in variants_spec:
                    start = perf_counter()
                    p, n = compact(*case, **options)
                    times[k].append(perf_counter() - start)
                    sizes.add(n)
                    variants.append(p)
                group.append(variants)
            outputs[k].append(group)
        if g == audit.GROUPS[-1]:
            break
    assert len(sizes) == 1
    return outputs, baseline, sizes.pop(), budget, times


def run():
    outputs, baseline, n, budget, times = collect(({}, {"forget": True}))
    doc = {
        "run": 2081,
        "source": LOCK,
        "stateBytes": n,
        "fullBytes": budget,
        "lengths": {},
    }
    raw = {}
    for k, truth in zip(LENGTHS, baseline, strict=True):
        p = np.asarray(outputs[k])
        assert p.shape == (*truth.shape[:2], 2, 2, 64)
        raw[str(k)] = p
        row = compare(p, truth)
        a = row["retain"]
        row["close"] = n * 40 <= budget and a["mean"] <= 0.001 and a["q99"] <= 0.01
        row["retentionBetter"] = a["mean"] < row["forget"]["mean"]
        doc["lengths"][str(k)] = row
    doc["predictionMet"] = all(
        v["close"] and v["retentionBetter"] for v in doc["lengths"].values()
    )
    return raw, doc, times


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        raw, doc, times = run()
    if PATH.exists():
        with np.load(PATH) as f:
            assert set(raw) == set(f.files)
            for k, v in raw.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        with PATH.open("xb") as f:
            np.savez_compressed(f, **raw)
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, indent=2)
            f.write("\n")
    doc["raw"] = tree.sha(PATH)
    print(json.dumps(doc, sort_keys=True, indent=2, allow_nan=False))
