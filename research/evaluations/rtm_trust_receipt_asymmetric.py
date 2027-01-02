"""R1527. Bound all separate positive and negative thresholds without precision loss."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_trust_receipt_sweep as sw
import torch

s = sw.s
UNIT = 2**50
REF = s.anchor.post.panel.root / "rtm-autoresearch-1526-sweep.json"


def rounded(c, slope, den):
    upper = -((-c * UNIT) // den)
    linear = np.array(
        [-((-int(v) * UNIT) // den) for v in slope.flat], dtype=np.int64
    ).reshape(slope.shape)
    # Every state sum and partial sum below involves at most all terms.
    assert abs(upper) + sum(abs(int(x)) for x in linear.flat) < 2**61
    return upper, linear


def grids(change):
    c = change.ravel()
    peak = np.maximum.accumulate(-change, axis=-1).ravel()
    downs = np.r_[np.inf, np.unique(-c[c < 0])[::-1]]
    ups = np.r_[np.inf, np.unique(c[c > 0])[::-1]]
    pos = np.searchsorted(-ups, -c)
    moves = [[] for _ in downs]
    for j, (v, u) in enumerate(zip(c, peak, strict=True)):
        if u > 0:
            i = int(np.searchsorted(-downs, -u))
            if v == -u:
                moves[i].append((j, 0, 1))
            else:
                moves[i].append((j, 0, 3))
                if v < 0:
                    moves[int(np.searchsorted(-downs, v))].append((j, 3, 1))
    return downs, ups, pos, moves


def rows(change, grid, c, slope):
    _, ups, pos, moves = grid
    values = change.ravel()
    count, k = slope.shape
    assert count == len(values)
    # Before any positive evidence is admitted, only groups 0, 1 and 3 are live.
    total = np.zeros((4, k), dtype=np.int64)
    total[0] = slope.sum(0)
    bins = np.zeros((len(ups), k), dtype=np.int64)
    positive = values > 0
    np.add.at(bins, pos[positive], slope[positive])
    both = np.cumsum(bins, axis=0)
    for changes in moves:
        for j, old, new in changes:
            total[old] -= slope[j]
            total[new] += slope[j]
            if values[j] > 0:
                assert (old, new) == (0, 3)
                bins[pos[j]] -= slope[j]
        fresh = np.cumsum(bins, axis=0)
        recovered = both - fresh
        yield (
            c
            + int(total[1].max())
            + fresh.max(1)
            + (total[0] - fresh).max(1)
            + recovered.max(1)
            + (total[3] - recovered).max(1)
        )


def all_bounds(change, witnesses):
    grid = grids(change)
    downs, ups, _, _ = grid
    assert np.array_equal(downs, ups)
    ev = sw.events(change)
    assert len(ev) + 1 == len(ups)
    diagonal = []
    scans = []
    for c, linear in witnesses:
        diagonal.append(np.array(sw.sweep(linear, ev), dtype=np.int64) + c)
        scans.append(rows(change, grid, c, linear))
    peak = -(2**62)
    worst = None
    open_count = 0
    summaries = []
    for i, group in enumerate(zip(*scans, strict=True)):
        for d, g in zip(diagonal, group, strict=True):
            assert d[i] == g[i]
        line = np.minimum.reduce(group)
        # Strictly below 1/2000, accounting for the integer lattice.
        left = int(np.count_nonzero(line >= (UNIT + 1999) // 2000))
        open_count += left
        j = int(line.argmax())
        value = int(line[j])
        if value > peak:
            peak = value
            worst = [i, j]
        summaries.append([left, value, j])
    assert len(summaries) == len(downs)
    return {
        "size": [len(downs), len(ups)],
        "pairs": len(downs) * len(ups),
        "unresolved": open_count,
        "upper": s.base.fraction(peak, UNIT),
        "indices": worst,
        "thresholds": [
            float(t) if np.isfinite(t) else None
            for t in (downs[worst[0]], ups[worst[1]])
        ],
        "rowSummary": s.anchor.post.digest(summaries),
        "diagonal": int(np.minimum.reduce(diagonal).max()) / UNIT,
    }


def run(raw):
    ref = json.loads(REF.read_bytes())
    source = json.loads(sw.REF.read_bytes())
    assert s.anchor.post.digest(source) == ref["reference"]
    keys, v, _, _ = s.inputs(raw)
    assert keys == source["columns"] and source["source"] == s.LOCK
    a = raw["policies"]["off"]
    bit = raw["flags"][np.arange(len(a)), a[:, 1]].astype(int)
    vals = sw.evidence(raw["mass"], a)
    change = np.stack([s.select(vals, bit), s.select(vals, 1 - bit)], 1)
    results = {}
    for name, sl in s.anchor.score.err.PANELS.items():
        p, y, preds, deltas = [
            x.reshape(16, 16, *x.shape[1:])[sl]
            for x in (raw["base"], raw["labels"], v, change)
        ]
        prev = ref["results"][name]
        proofs = [source["results"][name]["5"], *prev["additional"]]
        records = []
        for row, proof in zip(prev["history"], proofs, strict=True):
            g = sw.group(deltas, row["threshold"] or np.inf)
            records.append(rounded(*sw.tangent(p, y, preds, g, proof)))
        result = all_bounds(deltas, records)
        diff = result["diagonal"] - prev["history"][-1]["upper"]["gain"]
        assert -1e-15 <= diff <= (deltas.size + 1) / UNIT + 1e-15
        results[name] = result
    return {
        "run": 1527,
        "reference": s.anchor.post.digest(ref),
        "newTargets": 0,
        "scale": UNIT,
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("basis", type=Path)
    torch.set_num_threads(1)
    s.anchor.post.b.decoder.print_report(
        run(s.anchor.score.err.inputs(parser.parse_args().basis))
    )
