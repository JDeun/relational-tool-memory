"""R2253–2255. Post-hoc single-history sensitivity on the sealed R2250 trial."""

import itertools
import json
import math

import numpy as np
import rtm_carry_online_current_explore_trial as trial

seal = trial.seal


def tails(values):
    active = [v for v in values if v != 0]
    if len(active) > 16:
        raise ValueError("sign enumeration is restricted to the return stratum")
    observed = math.fsum(active)
    lo = hi = 0
    n = 2 ** len(active)
    for signs in itertools.product((-1, 1), repeat=len(active)):
        x = math.fsum(v * s for v, s in zip(active, signs, strict=True))
        lo += x <= observed
        hi += x >= observed
    return {"combinations": n, "lower": lo / n, "upper": hi / n}


def influence(counts, totals, exact):
    ids = np.flatnonzero(counts).tolist()
    c = [int(counts[i]) for i in ids]
    a = [float(totals[i]) for i in ids]
    if len(ids) < 2:
        raise ValueError("need two distinct histories")
    n = sum(c)
    mean = math.fsum(a) / n
    omitted = [math.fsum(a[:i] + a[i + 1 :]) / (n - m) for i, m in enumerate(c)]
    mass = math.fsum(map(abs, a))
    result = {
        "history": ids,
        "requests": c,
        "contributions": a,
        "mean": mean,
        "omitted": omitted,
        "nonzero": sum(x != 0 for x in a),
        "flips": sum(x * mean < 0 for x in omitted),
        "zeros": omitted.count(0),
        "largestShare": max(map(abs, a)) / mass if mass else None,
        "range": [min(omitted), max(omitted)],
    }
    if exact:
        result["tails"] = tails(a)
    return result


def report():
    items, key, doc = seal.load()
    record = seal.SEAL.with_name("rtm-autoresearch-2250-exposure.json")
    assert key == "a064fcab97d59fce7008d6e7d652af3f415072c42ad99ae12e50265ce9502929"
    assert (
        seal.sha(record)
        == "1d48344e7e43dbf17b3ed76aa24ed2d2574fb206a10a095a27ef537e22314ac1"
    )
    ref = json.loads(record.read_text())
    assert ref == trial.report(items, key, doc)
    decoded = [
        trial.decode(item, trial.panel.b.fresh.read(seal.target(item["version"])), key)
        for item in items
    ]
    y, phase = map(np.concatenate, zip(*decoded, strict=True))
    matched = np.array([item["matched"] for item in items], bool).reshape(256)
    p = doc["forecast"]
    w = seal.frozen.scalar.WEIGHT
    rows = {}
    for j, schedule in enumerate(("usual", "shifted")):
        s = slice(128 * j, 128 * (j + 1))
        rows[schedule] = {}
        masks = {
            "all": np.ones_like(y[s], bool),
            "matchedReturn": (phase[s] == 3) & matched[s, None],
        }
        for name in seal.MAIN:
            rows[schedule][name] = {}
            q = p[seal.frozen.NAMES.index(name), s]
            difference = (q - p[0, s]) * (q + p[0, s] - 2 * y[s, None])
            d = np.einsum("hpt,p->ht", difference, w)
            for group, m in masks.items():
                result = influence(m.sum(-1), (d * m).sum(-1), group == "matchedReturn")
                prior = ref["rows"][schedule]["primary"][name][group]
                assert sum(result["requests"]) == prior["n"]
                assert abs(prior["mean"] - result["mean"]) < 1e-13
                rows[schedule][name][group] = result
    return {"run": 2255, "seal": key, "source": seal.sha(record), "rows": rows}


if __name__ == "__main__":
    trial.torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
