"""R1529. Average two certified affine supports before maximizing a shared action."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import rtm_trust_receipt_refine as r
import torch

a, s = r.a, r.s
REF = s.anchor.post.panel.root / "rtm-autoresearch-1528-refined.json"


def terms(change, grid, linear, pending):
    # Decompose a row into five vectors of linear coefficients.
    _, ups, pos, moves = grid
    values = change.ravel()
    totals = np.zeros((4, linear.shape[1]), dtype=np.int64)
    totals[0] = linear.sum(0)
    bins = np.zeros((len(ups), linear.shape[1]), dtype=np.int64)
    np.add.at(bins, pos[values > 0], linear[values > 0])
    both = np.cumsum(bins, axis=0)
    out = []
    for i, changes in enumerate(moves):
        for j, old, new in changes:
            totals[old] -= linear[j]
            totals[new] += linear[j]
            if values[j] > 0:
                bins[pos[j]] -= linear[j]
        if i in pending:
            js = pending[i][0]
            fresh = np.cumsum(bins[: js[-1] + 1], axis=0)[js]
            again = both[js] - fresh
            out.append(
                np.stack(
                    [
                        totals[0] - fresh,
                        np.broadcast_to(totals[1], fresh.shape),
                        fresh,
                        totals[3] - again,
                        again,
                    ],
                    axis=1,
                )
            )
    return np.concatenate(out)


def paired(change, grid, records, pending):
    rows = sorted(pending)
    best = 2 * np.concatenate([pending[i][1] for i in rows])
    coords = np.array([(i, int(j)) for i in rows for j in pending[i][0]])
    parts = [(c, terms(change, grid, v, pending)) for c, v in records]
    single = np.minimum.reduce([c + m.max(-1).sum(1) for c, m in parts])
    np.testing.assert_array_equal(best, 2 * single)
    trace = []
    for i, j in combinations(range(len(parts)), 2):
        left, x = parts[i]
        right, y = parts[j]
        mixed = left + right + (x + y).max(-1).sum(1)
        best = np.minimum(best, mixed)
        trace.append(
            [i, j, int((best >= (2 * a.UNIT + 1999) // 2000).sum()), int(best.max())]
        )
    return best, coords, trace


def inspect(report, change, grid, records, pending, discarded):
    assert report == json.loads(REF.read_bytes())
    assert len(records) == 13 and report["final"]["unresolved"] == 14310
    best, coords, trace = paired(change, grid, records, pending)
    maxval = max(2 * discarded, int(best.max()))
    return {
        "run": 1529,
        "newTargets": 0,
        "parent": s.anchor.post.digest(report),
        "trace": trace,
        "unresolved": int((best >= (2 * a.UNIT + 1999) // 2000).sum()),
        "upper": s.base.fraction(maxval, 2 * a.UNIT),
        "oldRejectedUpper": s.base.fraction(discarded, a.UNIT),
        "highestRemaining": coords[int(best.argmax())].tolist(),
        "remainingUpper": s.base.fraction(int(best.max()), 2 * a.UNIT),
        "cells": s.anchor.post.digest([coords.tolist(), best.tolist()]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("basis", type=Path)
    torch.set_num_threads(1)
    s.anchor.post.b.decoder.print_report(
        r.run(s.anchor.score.err.inputs(parser.parse_args().basis), inspect)
    )
