"""R6810. Independently replay the seven readers and grade their signed actions."""

import numpy as np
import rtm_repair_outcome_past as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6810, "verify")
READERS = (
    "adaptive",
    "constant",
    "past",
    "prompt",
    "uniform",
    "noInverse",
    "perRequest",
)
SCENARIOS = ("A", "B", "C", "D")
WRONG = 289
TIE = 1e-12
EQUAL = np.testing.assert_array_equal


def _inputs(p, ticket, q, x, y, action, bit):
    if (
        p.ndim != 2
        or ticket.ndim != 3
        or q.ndim != 5
        or x.ndim != 4
        or q.shape[0] != len(p)
        or q.shape[2:] != ticket.shape
        or x.shape[1:] != ticket.shape
        or y.shape != x.shape
        or action.shape != ticket.shape
        or bit.shape != q.shape[1:]
        or not all(
            a.size and np.isfinite(a).all() for a in (p, ticket, q, x, y, action, bit)
        )
        or ticket.dtype.kind not in "iu"
        or ticket.min() < 0
        or ticket.max() >= p.shape[1]
        or not np.isin(action, [-1, 1]).all()
        or not np.isin(bit, [0, 1]).all()
        or min(p.min(), q.min()) < 0
        or max(p.max(), q.max()) > 1
        or max(abs(x).max(), abs(y).max()) > 1 + 1e-6
    ):
        raise ValueError("Unexpected receipt, evidence or request layout")


def _update(weights, likelihood):
    joint = weights * likelihood
    return (63 * joint / joint.sum(-1, keepdims=True) + 1 / weights.shape[-1]) / 64


def replay(p, ticket, q, x, y, action, bit):
    """One panel. No priority, clean history or scoring-law argument is available."""
    _inputs(p, ticket, q, x, y, action, bit)
    p, q, x, y = (v.astype(float, copy=False) for v in (p, q, x, y))
    models, scenarios, groups, paths, times = q.shape
    shape = (models, scenarios, len(x), groups, paths)
    trust = np.empty((*shape, times, 3))
    choice = np.empty((models, len(READERS), *shape[1:], times), np.int8)
    moving = np.full((*shape, 3), 1 / 3)
    # Keep independent binary exponents for the undiscounted likelihood product.
    fraction, exponent = np.frexp(moving)
    binary = np.full((*shape, 2), 0.5)
    # An untouched request keeps its weights even during intervening receipts.
    rows = np.arange(np.prod(shape))
    local = np.full((len(rows), p.shape[1], 3), 1 / 3)

    for t in range(times):
        trust[..., t, :] = moving
        ids = ticket[..., t]
        index = np.broadcast_to(ids, shape).ravel()
        remembered = local[rows, index].reshape(*shape, 3)
        old = np.broadcast_to(p[:, ids][:, None], (models, scenarios, groups, paths))
        source = np.stack((old, 1 - old, q[..., t]), -1)[:, :, None]
        # Form each hypothesis's signed expected advantage separately.
        advantage = source * x[..., t, None] - (1 - source) * y[..., t, None]
        same, current = advantage[..., 0], advantage[..., 2]
        product = np.ldexp(fraction, exponent - exponent.max(-1, keepdims=True))
        reduced = advantage[..., [0, 2]]
        scores = np.stack(
            (
                (moving * advantage).sum(-1),
                (product * advantage).sum(-1) / product.sum(-1),
                same,
                current,
                advantage.mean(-1),
                (binary * reduced).sum(-1),
                (remembered * advantage).sum(-1),
            ),
            axis=1,
        )
        choice[..., t] = (scores > TIE).astype(np.int8) - (scores < -TIE).astype(
            np.int8
        )

        # Only the randomized action's outcome, after all choices at this step.
        first = 0.61375 + 0.21375 * action[..., t] * x[..., t]
        second = 0.61375 - 0.21375 * action[..., t] * y[..., t]
        chance = source * first[..., None] + (1 - source) * second[..., None]
        observed = bit[None, :, None, ..., t, None]
        likelihood = np.where(observed == 1, chance, 1 - chance)
        moving = _update(moving, likelihood)
        fraction, step = np.frexp(fraction * likelihood)
        exponent += step
        binary = _update(binary, likelihood[..., [0, 2]])
        local[rows, index] = _update(remembered, likelihood).reshape(-1, 3)
    return choice, trust


def periods(choice, edge):
    """Score from two action utilities with half credit for an exact tie."""
    if (
        choice.ndim != 7
        or choice.shape[-1] != 720
        or edge.shape != (choice.shape[2], *choice.shape[-3:])
        or not np.isfinite(edge).all()
        or abs(edge).max() > 1 + 1e-12
        or not np.isin(choice, [-1, 0, 1]).all()
    ):
        raise ValueError(
            "Expected complete trajectories and bounded utility directions"
        )
    plus = 0.61375 + 0.21375 * edge[None, None, :, None].astype(float)
    minus = 1.2275 - plus
    prob = np.where(choice > 0, plus, np.where(choice < 0, minus, 0.61375))
    return np.stack([s.mean(-1) for s in np.split(prob, 3, axis=-1)], -1)


def check(p, stream, policy, score):
    """One panel. Replaying corrected receipts is exactly replaying stream['bit']."""
    args = (p, *(stream[k] for k in ("ticket", "q", "x", "y", "action")))
    bit = stream["bit"]
    clean, trust = replay(*args, bit)
    wrong = bit.copy()
    wrong[..., WRONG] = 1 - wrong[..., WRONG]
    corrupt, _ = replay(*args, wrong)
    EQUAL(clean[..., : WRONG + 1], corrupt[..., : WRONG + 1])
    for key, target in (
        ("choice", clean),
        ("badChoice", corrupt),
        ("fixedChoice", clean),
    ):
        actual = policy[key]
        if actual.dtype.kind != "i" or actual.shape != target.shape:
            raise ValueError("Invalid signed action record")
        EQUAL(actual, target)
    recorded = policy["trust"]
    if (
        recorded.shape != trust.shape
        or recorded.dtype.kind != "f"
        or recorded.dtype.itemsize not in (4, 8)
        or not np.isfinite(recorded).all()
        or recorded.min() < 0
        or recorded.max() > 1
    ):
        raise ValueError("Invalid trust record")
    tol = 1e-7 if recorded.dtype.itemsize == 4 else 1e-10
    np.testing.assert_allclose(recorded, trust, atol=tol, rtol=0)
    np.testing.assert_allclose(recorded.sum(-1, dtype=float), 1.0, atol=tol, rtol=0)
    path = periods(clean, score["edge"])
    if score["path"].shape != path.shape or not np.isfinite(score["path"]).all():
        raise ValueError("Invalid period grade")
    np.testing.assert_allclose(path, score["path"], atol=1e-12, rtol=0)
    return {
        "restored": (policy["choice"] == policy["fixedChoice"]).all(-1),
        "changed": (clean != corrupt).sum(-1),
        "trustError": abs(trust - recorded).max(-2),
        "pathError": abs(path - score["path"]),
    }


def report():
    if tuple(src.READERS) != READERS or tuple(src.SCENARIOS) != SCENARIOS:
        raise ValueError("Reader or scenario order changed")
    p = io.load(src.DEST, PINS[6806])["p"]
    w, u, g = (
        io.load(src.file(n, key), PINS[n])
        for n, key in ((6807, "stream"), (6808, "policy"), (6809, "score"))
    )
    if (
        p.shape != (2, 48)
        or w["ticket"].shape != (2, 2, 16, 720)
        or w["q"].shape != (2, 2, 4, 2, 16, 720)
        or w["x"].shape != (2, 2, 2, 16, 720)
        or w["y"].shape != w["x"].shape
        or w["action"].shape != w["ticket"].shape
        or w["bit"].shape != (2, 4, 2, 16, 720)
        or g["edge"].shape != w["bit"].shape
        or g["path"].shape != (2, 2, 7, 4, 2, 2, 16, 3)
        or u["restored"].shape != (2, 2, 4, 2, 2, 16)
        or u["restored"].dtype.kind != "b"
        or not u["restored"].all()
        or u["trust"].shape != (2, 2, 4, 2, 2, 16, 720, 3)
        or any(
            u[k].shape != (2, 2, 7, 4, 2, 2, 16, 720)
            for k in ("choice", "badChoice", "fixedChoice")
        )
    ):
        raise ValueError("Missing panel or path")
    rows = []
    for i in (0, 1):
        stream = {k: w[k][i] for k in ("ticket", "q", "x", "y", "action", "bit")}
        policy = {k: u[k][i] for k in ("choice", "badChoice", "fixedChoice", "trust")}
        score = {k: g[k][i] for k in ("edge", "path")}
        rows.append(check(p, stream, policy, score))
    out = {k: np.stack([v[k] for v in rows]) for k in rows[0]}
    return {
        "run": 6810,
        "registration": REG,
        "sources": [PINS[n] for n in range(6806, 6810)],
        "freeze": PINS[6808],
        "readers": READERS,
        "scenarios": SCENARIOS,
        "layout": (
            "Panel, model, reader, scenario, damage, population and path. Changed counts "
            "decisions differing after a corrupted randomized outcome at zero-based step 289. "
            "Restored requires the entire corrected action sequence to match the clean replay. "
            "TrustError omits reader, appends each hypothesis and takes maxima over time. "
            "PathError appends three 240-step periods. Input generation and edge construction "
            "are separate from this causal reader and scoring audit."
        ),
    }, {
        **out,
        "maxTrustError": out["trustError"].max(),
        "maxPathError": out["pathError"].max(),
        "passed": np.asarray(out["restored"].all()),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
