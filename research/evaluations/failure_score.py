"""Independent exhaustive audit of two-probe policies.

Enumerate deterministic plans explicitly. Use the method's own predicted law
to decide and the reference law only to integrate the already chosen policy.
Scores for fixed observations are counterfactual diagnostics on the same cases.
"""

from itertools import product

import numpy as np


def _trees(available):
    yield from range(3)
    for probe in available:
        children = tuple(_trees(tuple(p for p in available if p != probe)))
        for low, high in product(children, repeat=2):
            yield probe, low, high


def _catalog(available):
    """For each tree and each potential reply pair, record exact reward events."""
    codes = []
    rows = []
    for tree in _trees(available):
        codes.append(3 + tree[0] if isinstance(tree, tuple) else tree)
        row = np.zeros((5, 2, 2))
        for x, y in product(range(2), repeat=2):
            node = tree
            while isinstance(node, tuple):
                probe = node[0]
                row[3 + probe, x, y] = 1
                node = node[1 + (x, y)[probe]]
            row[node, x, y] = 1
        rows.append(row.reshape(-1))
    return np.array(codes), np.stack(rows, axis=1)


_CATALOG = {a: _catalog(a) for a in [(), (0,), (1,), (0, 1)]}


def _decision(p, n, costs, available):
    # For zero-probability evidence the whole row is zero, hence stop at 0.
    code, table = _CATALOG[available]
    gains = n[:, None, None, None] * p
    fees = -costs[:, :, None, None] * p.sum(axis=1, keepdims=True)
    weights = np.concatenate((gains, fees), axis=1).reshape(len(n), 20)
    values = weights @ table
    # Catalog order is all stops in ascending code followed by X then Y.
    cutoff = values.max(axis=1, keepdims=True) - n[:, None] * 1e-12
    return code[np.argmax(values >= cutoff, axis=1)]


def _law(a, batch):
    p = np.asarray(a, dtype=np.float64)
    if p.shape != (batch, 3, 2, 2) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid joint law")
    mass = p.sum(axis=(1, 2, 3), keepdims=True)
    if not np.allclose(mass, 1, atol=1e-8, rtol=0):
        raise ValueError("Unnormalized joint law")
    return p / mass


def _codes(a, shape, low, high):
    z = np.asarray(a)
    if (
        z.shape != shape
        or not np.issubdtype(z.dtype, np.integer)
        or (z < low).any()
        or (z > high).any()
    ):
        raise ValueError("Invalid discrete data")
    return z


def _condition(p, x=None, y=None):
    q = p.copy()
    if x is not None:
        q[:, :, 1 - x, :] = 0
    if y is not None:
        q[:, :, :, 1 - y] = 0
    mass = q.sum(axis=(1, 2, 3), keepdims=True)
    return q / np.where(mass > 0, mass, 1)


def _audit(entry, n, costs, replies, oracle):
    """Validate traces and integrate each policy over four possible reply pairs."""
    b = len(n)
    ix = np.arange(b)
    p = _law(entry["joint"], b)
    trace = _codes(entry["trace"], (b, 3), -1, 4)
    prior = p.sum(axis=(2, 3))
    root = _decision(p, n, costs, (0, 1))
    blind = _decision(p, n, costs, ())
    second = {}
    for r in (0, 1):
        after_x = _condition(p, x=r)
        second[0, r] = _decision(after_x, n, costs, (1,))
        second[1, r] = _decision(_condition(p, y=r), n, costs, (0,))
        second[2, r] = _decision(after_x, n, costs, ())
    expected = np.zeros(b)
    predicted = np.zeros_like(trace)
    final = np.zeros_like(prior)
    full = np.zeros(b, dtype=int)
    only_x = np.zeros(b, dtype=int)
    for x, y in product(range(2), repeat=2):
        pair = _condition(p, x, y)
        both = _decision(pair, n, costs, ())
        step = np.select(
            [root == 3, root == 4], [second[0, x], second[1, y]], default=-1
        )
        last = np.where(step >= 3, both, -1)
        answer = np.where(root < 3, root, np.where(step < 3, step, last))
        paid = ((root == 3) | (step == 3)) * costs[:, 0] + (
            (root == 4) | (step == 4)
        ) * costs[:, 1]
        # This branch is weighted by the reference law, with no access to its
        # hidden cause or to unasked replies when selecting either action.
        expected += oracle[ix, answer, x, y] * n - oracle[:, :, x, y].sum(axis=1) * paid
        observed = (replies[:, 0] == x) & (replies[:, 1] == y)
        predicted[observed] = np.column_stack((root, step, last))[observed]
        full[observed] = both[observed]
        only_x[observed] = second[2, x][observed]
        posterior = np.select(
            [(root < 3)[:, None], (step >= 3)[:, None], (root == 3)[:, None]],
            [prior, pair.sum(axis=(2, 3)), _condition(p, x=x).sum(axis=(2, 3))],
            default=_condition(p, y=y).sum(axis=(2, 3)),
        )
        final[observed] = posterior[observed]
    if not np.array_equal(trace, predicted):
        raise ValueError("Illegal or nonoptimal action sequence")
    count = (trace >= 3).sum(axis=1)
    return {
        "trace": trace,
        "answer": trace[ix, count],
        "count": count,
        "expected": expected,
        "prior": prior,
        "final": final,
        "blind": blind,
        "always": full,
        "forced_x": only_x,
    }


def _primary(a, truth, n, cost):
    trace = a["trace"]
    price = (trace == 3).any(axis=1) * cost[:, 0] + (trace == 4).any(axis=1) * cost[
        :, 1
    ]
    guess = a["answer"]
    right = guess == truth
    blind = a["blind"] == truth
    always = a["always"] == truth
    x = a["forced_x"] == truth
    ix = np.arange(len(truth))
    first = trace[:, 0]
    return {
        "path": (guess == 1) == (truth == 1),
        "block": (guess != 0) == (truth != 0),
        "both": right,
        "net": n * right - price,
        "expected": a["expected"],
        "cost": price,
        "n0": a["count"] == 0,
        "n1": a["count"] == 1,
        "n2": a["count"] == 2,
        "xfirst": first == 3,
        "yfirst": first == 4,
        "blind": blind,
        "always": always,
        "forced_x": x,
        "fixed_net": n * always - cost.sum(axis=1),
        "blind_net": n * blind,
        "forced_x_net": n * x - cost[:, 0],
        "prior_nll": -np.log(np.maximum(a["prior"][ix, truth], 1e-15)),
        "final_nll": -np.log(np.maximum(a["final"][ix, truth], 1e-15)),
    }


def _same(a, b):
    return (np.asarray(a["joint"]) == np.asarray(b["joint"])).all(axis=(1, 2, 3)) & (
        np.asarray(a["trace"]) == np.asarray(b["trace"])
    ).all(axis=1)


def _summaries(metrics, group):
    masks = {"all": np.ones(len(group), dtype=bool)}
    masks.update({f"omit{i}": group != i for i in range(4)})
    masks.update({f"group{i}": group == i for i in range(4)})
    result = {}
    for name, mask in masks.items():
        count = int(mask.sum())
        totals = {"cases": count}
        for k, v in metrics.items():
            total = v[mask].sum().item()
            totals[k] = (
                (total / count if count else None) if k.endswith("_nll") else total
            )
        result[name] = totals
    return result


def score(payload):
    """Audit one split. Losses are mean natural-log losses with a 1e-15 floor.

    Empty subsets have zero totals and null mean losses. Edit statistics are
    omitted when the corresponding interventions are absent.
    """
    batch = len(payload["truth"])
    if not batch:
        raise ValueError("Empty split")
    group = _codes(payload["group"], (batch,), 0, 3)
    truth = _codes(payload["truth"], (batch,), 0, 2)
    replies = _codes(payload["replies"], (batch, 2), 0, 1)
    n = np.asarray(payload["n"], dtype=float)
    costs = np.asarray(payload["costs"], dtype=float)
    if (
        n.shape != (batch,)
        or costs.shape != (batch, 2)
        or any(not np.isfinite(v).all() or (v < 0).any() for v in (n, costs))
    ):
        raise ValueError("Invalid rewards or costs")
    oracle = _law(payload["oracle"], batch)
    out = {}
    for name, entry in payload["methods"].items():
        base = _audit(entry, n, costs, replies, oracle)
        metrics = _primary(base, truth, n, costs)
        other = {
            k: _audit(entry[k], n, costs, replies, oracle)
            for k in ("edit", "undo", "redo")
            if k in entry
        }
        if "edit" in other:
            edit = other["edit"]
            metrics["edited_changed"] = edit["answer"] != base["answer"]
            metrics["edited_trace_changed"] = (edit["trace"] != base["trace"]).any(
                axis=1
            )
            metrics["edited_first_changed"] = edit["trace"][:, 0] != base["trace"][:, 0]
            metrics["edited_lost"] = metrics["both"] & (edit["answer"] != truth)
            metrics["edited_gained"] = ~metrics["both"] & (edit["answer"] == truth)
            if "undo" in other:
                metrics["recovered"] = metrics["edited_lost"] & (
                    other["undo"]["answer"] == truth
                )
            if "redo" in other:
                metrics["redo_equal"] = _same(entry["edit"], entry["redo"])
        if "undo" in other:
            metrics["undo_equal"] = _same(entry, entry["undo"])
        out[name] = _summaries(metrics, group)
    return out
