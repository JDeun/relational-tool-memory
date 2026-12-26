"""R1528. Refine the shifted cells without revisiting previously rejected pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_trust_receipt_asymmetric as a
import torch

sw, s = a.sw, a.s
PREVIOUS = s.anchor.post.panel.root / "rtm-autoresearch-1527-asymmetric.json"
CUT = (a.UNIT + 1999) // 2000


def initial(change, grid, records):
    pending = {}
    discarded = -(2**62)
    scans = [a.rows(change, grid, c, linear) for c, linear in records]
    for i, rows in enumerate(zip(*scans, strict=True)):
        line = np.minimum.reduce(rows)
        accepted = line >= CUT
        js = np.flatnonzero(accepted)
        if len(js):
            pending[i] = (js, line[js])
        if not accepted.all():
            discarded = max(discarded, int(line[~accepted].max()))
    return pending, discarded


def update(change, grid, c, linear, pending, discarded):
    # Replay all transitions. Recompute cumulative support only for pending rows.
    _, ups, pos, moves = grid
    values = change.ravel()
    totals = np.zeros((4, linear.shape[1]), dtype=np.int64)
    totals[0] = linear.sum(0)
    bins = np.zeros((len(ups), linear.shape[1]), dtype=np.int64)
    np.add.at(bins, pos[values > 0], linear[values > 0])
    all_support = np.cumsum(bins, axis=0)
    top = max(pending)
    for i, steps in enumerate(moves):
        if i > top:
            break
        for j, old, new in steps:
            totals[old] -= linear[j]
            totals[new] += linear[j]
            if values[j] > 0:
                bins[pos[j]] -= linear[j]
        if i not in pending:
            continue
        js, prev = pending[i]
        fresh = np.cumsum(bins[: js[-1] + 1], axis=0)[js]
        again = all_support[js] - fresh
        row = (
            c
            + int(totals[1].max())
            + fresh.max(1)
            + (totals[0] - fresh).max(1)
            + again.max(1)
            + (totals[3] - again).max(1)
        )
        line = np.minimum(prev, row)
        keep = line >= CUT
        if not keep.all():
            discarded = max(discarded, int(line[~keep].max()))
        if keep.any():
            pending[i] = (js[keep], line[keep])
        else:
            del pending[i]
    return discarded


def summarize(pending, discarded):
    indices = None
    top = discarded
    left = 0
    for i, (js, line) in sorted(pending.items()):
        left += len(js)
        j = int(line.argmax())
        if line[j] > top:
            top = int(line[j])
            indices = [i, int(js[j])]
    return {
        "unresolved": left,
        "upper": s.base.fraction(top, a.UNIT),
        "indices": indices,
    }


def labels(change, low, high):
    no = change <= -low
    yes = change >= high
    seen = np.logical_or.accumulate(no, axis=-1)
    return np.where(no, 1, np.where(yes, np.where(seen, 4, 2), np.where(seen, 3, 0)))


def run(raw, inspect=None):
    first = json.loads(sw.REF.read_bytes())
    second = json.loads(a.REF.read_bytes())
    last = json.loads(PREVIOUS.read_bytes())
    assert last["reference"] == s.anchor.post.digest(second) and second[
        "reference"
    ] == s.anchor.post.digest(first)
    prev = last["results"]["shifted"]
    keys, v, _, _ = s.inputs(raw)
    assert keys == first["columns"]
    actions = raw["policies"]["off"]
    bit = raw["flags"][np.arange(len(actions)), actions[:, 1]].astype(int)
    z = sw.evidence(raw["mass"], actions)
    delta = np.stack([s.select(z, bit), s.select(z, 1 - bit)], 1)
    p, y, v, change = [
        x.reshape(16, 16, *x.shape[1:])[8:]
        for x in (raw["base"], raw["labels"], v, delta)
    ]
    grid = a.grids(change)
    info = second["results"]["shifted"]
    records = []
    for row, proof in zip(
        info["history"],
        [first["results"]["shifted"]["5"], *info["additional"]],
        strict=True,
    ):
        g = sw.group(change, row["threshold"] or np.inf)
        records.append(a.rounded(*sw.tangent(p, y, v, g, proof)))
    pending, discarded = initial(change, grid, records)
    current = summarize(pending, discarded)
    assert all(current[k] == prev[k] for k in current)
    results = []
    for _ in range(8):
        if not pending:
            break
        i, j = current["indices"]
        low, high = grid[0][i], grid[1][j]
        groups = labels(change, low, high)
        proof = s.solve(p, y, v, groups, 5)
        c, linear = a.rounded(*sw.tangent(p, y, v, groups, proof))
        records.append((c, linear))
        discarded = update(change, grid, c, linear, pending, discarded)
        current = summarize(pending, discarded)
        results.append(
            {
                "indices": [i, j],
                "thresholds": [
                    float(t) if np.isfinite(t) else None for t in (low, high)
                ],
                "proof": proof,
                "after": current,
            }
        )
        if not proof["lower"]["below"]:
            break
    report = {
        "run": 1528,
        "newTargets": 0,
        "parent": s.anchor.post.digest(last),
        "additional": results,
        "final": current,
    }
    if inspect is not None:
        return inspect(report, change, grid, records, pending, discarded)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("basis", type=Path)
    torch.set_num_threads(1)
    s.anchor.post.b.decoder.print_report(
        run(s.anchor.score.err.inputs(parser.parse_args().basis))
    )
