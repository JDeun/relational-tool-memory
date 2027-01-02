"""Rescore fixed forecasts, with paired uncertainty across seven-day blocks."""

import hashlib
import json
import lzma
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path("research/results/rtm-night-495")
DAY = 86400


def read(tag):
    raw = (BASE / f"{tag}.json.xz").read_bytes()
    return json.loads(lzma.decompress(raw)), hashlib.sha256(raw).hexdigest()


def bucket():
    return defaultdict(lambda: defaultdict(Counter))


def contribution(tally, prob, y, selected, mask):
    valid = mask & ((y == 0) | (y == 1))
    failures = mask & (y == 1)
    use = mask & selected
    tally.update(
        rows=int(mask.sum()),
        valid=int(valid.sum()),
        fails=int(failures.sum()),
        budget=int(use.sum()),
        inspected_valid=int((use & valid).sum()),
        hits=int((use & failures).sum()),
        squared=float(np.square(prob[valid] - y[valid]).sum()),
        correct=int(((prob[valid] >= 0.5) == y[valid]).sum()),
    )


def add(s, table, blocks):
    y = np.array(s["y"])
    n = len(y)
    assert n and len(s["context"]) == n
    day = s["start"] // DAY
    assert day >= 230
    states = np.asarray([r[0] for r in s["context"]])
    last = np.asarray([-1 if r[1] is None else r[1] for r in s["context"]])
    assert np.all((states == "new") == (last == -1))
    masks = {
        "all": np.ones(n, bool),
        "early" if day < 370 else "late": np.ones(n, bool),
    }
    for key in ("new", "same", "changed"):
        match = states == key
        masks[key] = match
        if key != "new":
            for bit in (0, 1):
                masks[f"{key}-{bit}"] = match & (last == bit)
    k = (n + 9) // 10
    assert np.max(np.abs(np.array(s["p"]["inside"]) - s["p"]["external"])) <= 1.01e-10
    for m, p in s["p"].items():
        prob = np.asarray(p)
        assert prob.shape == (n,) and np.all((prob >= 0) & (prob <= 1))
        selected = np.zeros(n, bool)
        selected[np.argsort(-prob, kind="stable")[:k]] = True
        for label, mask in masks.items():
            if mask.any():
                contribution(table[label][m], prob, y, selected, mask)
        if n >= 2 and np.isin(y[:2], [0, 1]).all():
            a, b = (prob[:2] >= 0.5) == y[:2]
            for label in ("all", "early" if day < 370 else "late"):
                table[label][m].update(
                    pairs=1, first=int(a), second=int(b), both=int(a and b)
                )
        contribution(blocks[(day - 230) // 7][m], prob, y, selected, masks["all"])


def intervals(blocks, seed):
    # Paired nonoverlapping date blocks. Resampling uncertainty, not an IID row test.
    values = list(blocks.values())
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(values), size=(2000, len(values)))
    out = {}
    for m in values[0]:
        r = np.asarray(
            [
                [
                    v["inside"]["hits"] - v[m]["hits"],
                    v["inside"]["squared"] - v[m]["squared"],
                    v["inside"]["valid"],
                ]
                for v in values
            ]
        )
        z = r[idx].sum(axis=1)
        out[m] = {
            "extra_hits": np.percentile(z[:, 0], [2.5, 97.5]).tolist(),
            "extra_brier": np.percentile(z[:, 1] / z[:, 2], [2.5, 97.5]).tolist(),
        }
    return out


def report(tab, blocks, seed):
    data = {}
    for label, group in tab.items():
        data[label] = {}
        for m, c in group.items():
            data[label][m] = {
                **c,
                "brier": c["squared"] / c["valid"] if c["valid"] else None,
                "recall": c["hits"] / c["fails"] if c["fails"] else None,
            }
    return {"metrics": data, "n_blocks": len(blocks), "paired": intervals(blocks, seed)}


def main():
    output = {}
    seen = set()
    joined = bucket()
    jointblocks = bucket()
    for j, tag in enumerate(("a", "b")):
        raw, digest = read(tag)
        table = bucket()
        weeks = bucket()
        starts = []
        for s in raw["sessions"]:
            assert s["sid"] not in seen and int(s["sid"][:2], 16) // 16 == j
            seen.add(s["sid"])
            starts.append(s["start"])
            add(s, table, weeks)
        assert starts == sorted(starts)
        for dst, src in [(joined, table), (jointblocks, weeks)]:
            for label, group in src.items():
                for m, row in group.items():
                    dst[label][m].update(row)
        details = report(table, weeks, 488301001 + j)
        output[tag] = {
            "sha256": digest,
            "stats": raw["stats"],
            "train": raw["trained"],
            "train_fail": raw["train_fail"],
            "test_sessions": len(starts),
            **details,
        }
        del raw
    output["merged"] = report(joined, jointblocks, 488301003)
    print(json.dumps(output, sort_keys=True, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
