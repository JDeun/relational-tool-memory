"""Build eight disjoint common fits and source-only conditional memories."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_ladder_archive import passive
from rtm_repair_memodaydory_ladder_collect import text_only
from rtm_repair_memodaydory_ladder_fit import fold
from rtm_repair_memodaydory_ladder_prior import derive
from rtm_repair_memodaydory_ladder_text import contexts, render
from rtm_repair_memodaydory_parity_study import history


def labels(root):
    data = history(root)
    ids = contexts()
    y = np.zeros((8, 6, 2), bool)
    for t, d in enumerate(data):
        if set(ids[t]) != {a for a, k in d}:
            raise ValueError("Wrong training controls")
        for i, x in enumerate(ids[t]):
            y[t, i] = d[x, 0], d[x, 1]
    return y


def stack(rows):
    return {k: np.stack([row[k] for row in rows]) for k in rows[0]}


def memory(xs, outcomes, i):
    records = [
        (int(x), k, bool(outcomes[j, k]))
        for j, x in enumerate(xs)
        if j != i
        for k in range(2)
    ]
    x = xs[i]
    active = derive(records, x)
    a, b, y = records[0]
    records[0] = (a, b, not y)
    edited = derive(records, x)
    records.pop(0)
    records.insert(0, (a, b, y))
    restored = derive(records, x)
    if any(v.tobytes() != restored[k].tobytes() for k, v in active.items()):
        raise ArithmeticError("Restoration mismatch")
    return {
        tag + "_" + k: v
        for tag, d in (("active", active), ("edited", edited), ("restored", restored))
        for k, v in d.items()
    }


def parameters(h, y):
    result = []
    for t, xs in enumerate(contexts()):
        weights = fold(h, y, t)
        priors = stack([memory(xs, y[t], i) for i in range(6)])
        result.append({**{"w_" + k: v for k, v in weights.items()}, **priors})
    return stack(result)


def fit(folder):
    if not np.array_equal(text_only(folder / "questions.npz"), render()):
        raise ValueError("Mismatched inputs")
    h, _ = passive(folder)
    return parameters(h, labels(folder.parent))


if __name__ == "__main__":
    path = Path(sys.argv[1])
    heads = fit(path)
    file = path / "heads.npz"
    with file.open("xb") as f:
        np.savez(f, **heads)
    print(io.sha(file))
