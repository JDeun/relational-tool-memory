"""R1376–77. Exhaustive balanced selections with no shared historical record."""

import json
from itertools import product
from math import prod

import numpy as np
import rtm_trust_share_score as share
import torch

data, b, prior, score = share.data, share.b, share.prior, share.score


def options(pairs, matched, records):
    assert pairs.shape == (8, 2)
    masks = np.array(list(product((0, 1), repeat=8)))
    choices = pairs[np.arange(8), masks]
    choices = choices[matched[choices].sum(1) == 4]
    if not len(choices):
        return choices, None

    def key(x):
        items = [records[i] for i in x]
        assert len({p for pair in items for p in pair}) == 16
        return data.digest(["R1376", items])

    frozen = min(choices, key=key)
    return choices, frozen


def interval(gain, allowed, fixed):
    assert len(allowed) == len(fixed) > 0 and gain.ndim == 1
    stats = [gain[indices].mean(1) for indices in allowed]
    return {
        "min": float(np.mean([x.min() for x in stats])),
        "max": float(np.mean([x.max() for x in stats])),
        "expected": float(np.mean([x.mean() for x in stats])),
        "fixed": float(gain[np.stack(fixed)].mean()),
        "byStratum": [[float(v.min()), float(v.max())] for v in stats],
    }


def report():
    record = json.loads(share.SHARE.read_bytes())
    audit = json.loads((data.root / "rtm-autoresearch-1375-share.json").read_bytes())
    assert data.digest(record) == audit["links"] and audit["model"] == score.LOCK
    graph = record["trials"]["1347"]
    pairs = graph["components"]
    records = graph["instances"]
    outputs, ok = prior.check(score.fit.inputs())
    add, good, _ = score.compare(b.fresh.read(score.run.PATH), outputs)
    assert good and ok
    before, y, _, matched = prior.targets()
    flags = matched.ravel()
    rows = {
        k: ((v - y) ** 2).reshape(256, 64).mean(1)
        for k, v in (before | outputs | add).items()
    }
    panels = {}
    selected = []
    for label, start in (("usual", 0), ("shifted", 128)):
        ids = (
            share.design(
                [[i - start, j - start] for i, j in pairs if start <= i < start + 128]
            )
            + start
        )
        allowed, fixed = zip(*(options(a, flags, records) for a in ids), strict=True)
        n = list(map(len, allowed))
        result = {"counts": n, "combinations": str(prod(n)), "feasible": min(n) > 0}
        panels[label] = result
        if not result["feasible"]:
            continue
        current = np.stack(fixed)
        assert current.shape == (8, 8) and np.all(flags[current].sum(1) == 4)
        result["chosen"] = current.tolist()
        selected.extend(current.ravel())
        summary = {}
        for main, arms in audit["panels"][label].items():
            summary[main] = {}
            for k, d in arms.items():
                gain = rows[k] - rows[main]
                assert abs(gain[start : start + 128].mean() - d["gain"]) < 1e-12
                summary[main][k] = interval(gain, allowed, fixed)
        result["gains"] = summary
    originals = [p for i in selected for p in records[i]]
    assert len(set(originals)) == len(originals) == len(selected) * 2
    if all(v["feasible"] for v in panels.values()):
        assert len(selected) == 128
    return {
        "run": [1376, 1377],
        "source": data.digest(audit),
        "panels": panels,
        "histories": len(selected),
        "uniqueInstances": len(originals),
        "newTargets": 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    b.decoder.print_report(report())
