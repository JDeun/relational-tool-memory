"""R3117–3121. Train one common trust table using only R3066 development predictions."""

import json
import sys

import numpy as np
import rtm_carry_online_current_increment_strength as strength
import torch

b, trial, frozen = strength.b, strength.trial, strength.frozen
prev = frozen.refit.prev
LEVELS = {"support": 36, **strength.LEVELS}
LAMBDAS = {"main": 1 / 16, "strong": 1.0}


def indicators(steps, stop, flips, chosen, base, verified):
    # In the joint index the lower 36 values define the support group.
    cells = strength.groups(steps, stop, flips, chosen, base, verified)
    cells["support"] = cells["both"] % 36
    count, err = b.delay.prefix.audit(np.stack(list(cells.values()), -1), steps, flips)
    assert count > 0 and err == 0
    return cells


def baseline(n, docs, features, original, base):
    key = str(n)
    ref, _, parent, src, common = docs
    assert n not in ref["fits"][key]["trained"]
    cell = np.array(src["fits"][key]["cell"])
    w = np.array(common["fits"][key]["weights"]["common"]["theta"])[0]
    initial = np.array(parent["fits"][key]["theta"])[frozen.extra.BASE]
    _, _, _, _, ratio, _ = frozen.extra.stage(features, cell, w, initial)
    raw = original[:, :, :, frozen.extra.BASE]
    return raw + ratio * (base[:, None] - raw)


def fit(linear, square, penalty):
    # Minimize squared error plus a fixed penalty for moving from full trust.
    assert penalty > 0 and (square >= 0).all()
    x = ((linear / 2 + penalty) / (square + penalty)).clip(0, 1)
    assert (x[square == 0] == 1).all()
    grad = (square + penalty) * x - linear / 2 - penalty
    assert np.max(abs((x - grad).clip(0, 1) - x)) < 1e-10
    return x


def train(lock):
    assert lock == frozen.LOCK
    docs = frozen.weights()
    assert tuple(docs[0]["trials"]) == prev.TRIALS
    data, features = frozen.first.prior.materials()
    terms = {name: np.zeros((2, size)) for name, size in LEVELS.items()}
    gaps = []
    sources = {}
    for i, n in enumerate(prev.TRIALS):
        original, base, y, masks, steps, flips = data[i][0][1]
        d, stops, _, choices, key = prev.read.panels.archive.inputs(n)
        sources[n] = key
        np.testing.assert_array_equal(d["base"], base)
        np.testing.assert_array_equal(d["steps"], steps)
        np.testing.assert_array_equal(d["flips"], flips)
        pred = baseline(n, docs, features[i], original, base)
        h, p = np.indices(flips.shape)
        for t, schedule in enumerate(frozen.SCHEDULES):
            selected = choices[h, p, stops[t]]
            cells = indicators(steps, stops[t], flips, selected, base, d["verified"])
            diff = pred[:, t] - base
            lin = 2 * (y[:, None, :] - base) * diff
            square = diff**2
            gain = np.einsum("hpt,p->ht", lin - square, trial.W)
            for j, env in enumerate(("usual", "shifted")):
                s = slice(128 * j, 128 * (j + 1))
                for phase, mask in zip(prev.bounds.PHASES, masks, strict=True):
                    row = docs[0]["rows"][f"{env}/{schedule}/{phase}"]
                    value = gain[s][mask[s]].mean()
                    gaps.append(float(abs(value - row["byTrial"][i][-1][0])))
            for name, size in LEVELS.items():
                terms[name] += (
                    np.array(b.aggregate(cells[name], size, masks[0], lin, square))
                    * masks[0].sum()
                )
        print(n, max(gaps), file=sys.stderr, flush=True)
    assert len(gaps) == 120 and max(gaps) < 1e-12
    tables = {}
    for name, (a, q) in terms.items():
        tables[name] = {
            "linear": a.tolist(),
            "square": q.tolist(),
            "fractions": {
                tag: fit(a, q, penalty).tolist() for tag, penalty in LAMBDAS.items()
            },
        }
    return {
        "run": 3121,
        "source": lock,
        "trials": sources,
        "maxError": max(gaps),
        "tables": tables,
        "lambda": LAMBDAS,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(train(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
