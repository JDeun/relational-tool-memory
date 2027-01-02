"""Each decision sees its own likelihood once, through the local decoder."""

import json

import numpy as np

SEEDS = range(98501001, 98501009)


def unit(x):
    return x / x.sum(axis=-1, keepdims=True)


def filter_rows(start, anchor, rows, hazard=1 / 32):
    w = start
    prior = np.empty_like(rows)
    for i, y in enumerate(rows):
        prior[i] = (1 - hazard) * w + hazard * anchor
        w = unit(prior[i] * y)
    return prior, w


def trust(start, anchor, rows, mode, hazard=1 / 32):
    if mode == "fixed":
        return np.broadcast_to(start, rows.shape)
    if mode == "age":
        return filter_rows(start, anchor, np.ones_like(rows), hazard)[0]
    fwd = filter_rows(start, anchor, rows, hazard)[0]
    if mode == "early":
        return fwd
    assert mode == "wait"
    right = np.ones_like(start)
    out = fwd.copy()
    for i in reversed(range(len(rows))):
        out[i] = unit(fwd[i] * right)
        x = right * rows[i]
        right = unit((1 - hazard) * x + hazard * (x @ anchor))
    return out


def matrix_check(w, p, rows, h):
    trans = (1 - h) * np.eye(len(p)) + h * p[:, None]
    before = []
    for y in rows:
        w = trans @ w
        before.append(unit(w))
        w = unit(w * y)
    all_other = []
    for j, x in enumerate(before):
        # Future evidence likelihood for every possible state at j.
        likelihood = np.eye(len(w))
        for y in rows[j + 1 :]:
            likelihood = (trans @ likelihood) * y[:, None]
        all_other.append(unit(x * likelihood.sum(0)))
    return np.array(before), np.array(all_other), w


def amend(start, anchor, rows, updates, h):
    ledger = rows.copy()
    states = [start]
    for y in ledger:
        states.append(filter_rows(states[-1], anchor, y[None], h)[1])
    for i, y in updates:
        ledger[i] = y
        for j in range(i, len(rows)):
            states[j + 1] = filter_rows(states[j], anchor, ledger[j : j + 1], h)[1]
    return states[-1]


def trial(seed):
    rng = np.random.default_rng(seed)
    w, p = rng.dirichlet(np.ones(81), 2)
    rows = rng.uniform(0.01, 1, (16, 81))
    joint = rows * rng.uniform(0.02, 0.9, rows.shape)
    order = rng.permutation(16)
    errors = []
    changed = []
    for h in (0, 1 / 32, 0.5, 1):
        early = trust(w, p, rows, "early", h)
        full = trust(w, p, rows, "wait", h)
        base, ref, post = matrix_check(w, p, rows, h)
        tests = [
            abs(early - base).max(),
            abs(full - ref).max(),
            abs(filter_rows(w, p, rows, h)[1] - post).max(),
        ]
        for j in range(len(rows)):
            masked = rows.copy()
            masked[j] = 1
            assert np.array_equal(early[j], trust(w, p, masked, "early", h)[j])
            assert np.array_equal(full[j], trust(w, p, masked, "wait", h)[j])
            masked[j:] = joint[j:]
            assert np.array_equal(
                early[: j + 1], trust(w, p, masked, "early", h)[: j + 1]
            )
        updates = [(i, joint[i]) for i in order]
        new = filter_rows(w, p, joint, h)[1]
        for actions in (
            updates,
            updates + updates,
            list(reversed(updates)),
            updates + [(2, rows[2]), (2, joint[2])],
        ):
            tests.append(abs(new - amend(w, p, rows, actions, h)).max())
        wrong = unit(post * (joint / rows).prod(0))
        changed.append(float(abs(new - wrong).sum() / 2))
        errors.append(float(max(tests)))
    assert max(errors) < 1.0e-11
    return {"errors": errors, "wrong": changed}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
