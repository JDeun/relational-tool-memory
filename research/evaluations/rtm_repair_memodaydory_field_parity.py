"""Independent post-seal arithmetic for one physical two-site training trace."""

import numpy as np

ARMS = ("base", "write", "reverse", "erase", "reapply", "virtual", "full", "joint")
STATES = ("earlier", "source", "delta", "post", "exit")
SIGNALS = ("level", "trend", "relation", "message", "amplitude", "joint")
MIDDLE = (*STATES, *SIGNALS, "score")
FIELDS = (*MIDDLE, "pending", "tail", "final", "bits")
EPS = 1e-9
TAIL = 2e-4


def _array(x, shape, dtype):
    if (
        not isinstance(x, np.ndarray)
        or x.shape != shape
        or x.dtype != dtype
        or not np.isfinite(x).all()
    ):
        raise ValueError(f"Expected finite {dtype} {shape}")


def _validate(z, params, states, margin, plan):
    if (
        not isinstance(plan, tuple)
        or any(type(i) is not int for i in plan)
        or plan not in ((28, 31, 33), (25, 28, 30))
        or not isinstance(states, np.ndarray)
        or states.ndim != 4
        or states.shape[-1] < 1
        or not isinstance(z, dict)
        or not isinstance(params, dict)
    ):
        raise ValueError("Invalid field plan or captures")
    d = states.shape[-1]
    _array(states, (8, 52, 8, d), np.float32)
    _array(margin, (8, 8), np.float32)
    widths = {"level": d, "trend": d, "relation": 2 * d, "late": d, "scales": 3}
    if set(params) != set(widths):
        raise ValueError("Missing or unexpected coefficients")
    for key, width in widths.items():
        _array(params[key], (8, 4, width), np.float64)
    if (params["scales"] < 0).any():
        raise ValueError("Negative RMS")
    for key in STATES:
        _array(z.get(key), (8, 8, 8, d), np.float32)
    for key in (*SIGNALS, "score", "final"):
        _array(z.get(key), (8, 8, 4 if key == "relation" else 8), np.float64)
    _array(z.get("tail"), (8, 8, 8), np.float32)
    for key in ("pending", "bits"):
        _array(z.get(key), (8, 8, 8), np.bool_)


def _length(x):
    return np.sqrt(np.einsum("...i,...i->...", x, x))


def _unit(x):
    norm = _length(x)[..., None]
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)


def _shrink(x, t):
    return np.divide(x, np.hypot(t, x), out=np.zeros_like(x), where=t > 0)


def _signals(early, source, params):
    """Physical pairs remain contiguous. No assignments or labels are read."""
    earlier = early.astype(float)
    h = source.astype(float)
    norms = _length(h)
    if (norms == 0).any() or (_length(params["level"]) == 0).any():
        raise ValueError("Missing source state or direction")
    x = _unit(h)
    trend = _unit(x - _unit(earlier))
    w = params["level"].repeat(2, axis=1)
    a = np.einsum("bij,bij->bi", x, w)
    b = np.einsum("bij,bij->bi", trend, params["trend"].repeat(2, axis=1))
    left, right = x[:, ::2], x[:, 1::2]
    difference, product = np.split(params["relation"], 2, axis=2)
    r = np.einsum("bij,bij->bi", abs(left - right), difference) + np.einsum(
        "bij,bij->bi", left * right, product
    )
    t, u, v = np.moveaxis(params["scales"], 2, 0)
    unary = 0.5 * (_shrink(a, t.repeat(2, 1)) + _shrink(b, u.repeat(2, 1)))
    other = unary[:, np.arange(8) ^ 1]
    coupling = _shrink(r, v).repeat(2, 1)
    message = np.arctanh(np.tanh(other) * np.tanh(coupling))
    smaller = np.minimum(norms, norms[:, np.arange(8) ^ 1])
    amplitude = np.where(abs(a) < 0.25, 0.05 * smaller * message, 0.0)
    values = {
        "level": a,
        "trend": b,
        "relation": r,
        "message": message,
        "joint": unary + message,
        "amplitude": amplitude,
    }
    return values, _unit(w), smaller


def _mismatch(x, y):
    """Number of unequal elements, including differences in the sign of zero."""
    unsigned = np.dtype(f"u{x.itemsize}")
    return int(np.count_nonzero(x.view(unsigned) != y.view(unsigned)))


def _reference(ref, direction, actual_exit, late, arm):
    g = actual_exit.astype(float)
    if arm == "virtual":
        g += ref["amplitude"][..., None] * direction
    if (_length(g) == 0).any():
        raise ValueError("Zero readout state")
    score = np.einsum("bij,bij->bi", _unit(g), late)
    pending = abs(score) < 0.25
    if arm == "full":
        pending[:] = True
    elif arm == "joint":
        take = ref["amplitude"] != 0
        score[take] = ref["joint"][take]
        pending[take] = False
    return score, pending


def _arm(row, arm, ref, direction, smaller, late, states, plan, full_tail):
    earlier, source, exit_base = (states[:, j] for j in plan)
    expected, pending = _reference(ref, direction, row["exit"], late, arm)
    errors = {}
    bad = {}
    for key, target in {**ref, "score": expected}.items():
        error = abs(row[key] - target)
        errors[key] = float(error.max())
        bad[key] = int((error > EPS).sum())
    bad["earlierBits"] = _mismatch(row["earlier"], earlier)
    bad["sourceBits"] = _mismatch(row["source"], source)
    if arm in ("base", "erase", "virtual", "joint"):
        bad["exitBits"] = _mismatch(row["exit"], exit_base)

    # Separate the FP64 signal check from FP32 conversion of the recorded
    # amplitude. For inactive coordinates, preserve the original zero bits.
    delta = np.zeros_like(source)
    if arm in ("write", "reverse", "reapply", "full"):
        proposal = row["amplitude"][..., None] * direction
        delta = (-proposal if arm == "reverse" else proposal).astype(np.float32)
    post = np.where(delta != 0, source + delta, source)
    bad["deltaBits"] = _mismatch(row["delta"], delta)
    bad["postBits"] = _mismatch(row["post"], post)
    inactive = row["amplitude"] == 0
    bad["inactivePostBits"] = _mismatch(row["post"][inactive], source[inactive])
    proposed = _length(row["delta"].astype(float))
    effective = _length(row["post"].astype(float) - source)
    ratio = proposed / smaller
    bad["cap"] = int((ratio > 0.05 * (1 + np.finfo(np.float32).eps)).sum())
    bad["pending"] = int((pending != row["pending"]).sum())
    bad["droppedTail"] = int(np.count_nonzero(row["tail"][~row["pending"]]))
    recorded = np.where(row["pending"], row["tail"], row["score"])
    bad["finalBits"] = _mismatch(row["final"], recorded)
    predicted = np.where(pending, row["tail"], expected)
    bad["decision"] = int(((predicted > 0) != row["bits"]).sum())
    bad["recordedDecision"] = int(((row["final"] > 0) != row["bits"]).sum())
    if full_tail is not None:
        selected = row["pending"]
        target = full_tail[selected].astype(float)
        actual = row["tail"][selected].astype(float)
        err = abs(actual - target) / (1 + abs(target))
        errors["tailScaled"] = float(err.max(initial=0))
        bad["tailSign"] = int((np.sign(actual) != np.sign(target)).sum())
        bad["tailError"] = int((err > TAIL).sum())

    return {
        "passed": not any(bad.values()),
        "mismatches": bad,
        "errors": errors,
        "active": int((~inactive).sum()),
        "pending": int(row["pending"].sum()),
        "tailComparisons": int(row["pending"].sum()) if full_tail is not None else 0,
        "deltaNormMax": float(proposed.max()),
        "postMoveNormMax": float(effective.max()),
        "deltaRatioMax": float(ratio.max()),
        "postMoveRatioMax": float((effective / smaller).max()),
        "postChanged": int((effective > 0).sum()),
        "exitChanged": int((row["exit"] != exit_base).any(axis=-1).sum()),
    }


def verify(z, params, states, margin, plan):
    """Check a single plan in physical order. Shape or dtype corruption raises."""
    _validate(z, params, states, margin, plan)
    exact = {}
    for i, j, fields in ((0, 3, FIELDS), (1, 4, FIELDS), (1, 6, MIDDLE)):
        exact[f"{ARMS[i]}Vs{ARMS[j].capitalize()}"] = {
            k: _mismatch(z[k][i], z[k][j]) for k in fields
        }
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        ref, direction, smaller = _signals(
            states[:, plan[0]], states[:, plan[1]], params
        )
        late = params["late"].repeat(2, axis=1)
        references = {
            "base": margin,
            "virtual": margin,
            "joint": margin,
            "write": z["tail"][6],
        }
        arms = {}
        for i, arm in enumerate(ARMS):
            row = {key: z[key][i] for key in FIELDS}
            arms[arm] = _arm(
                row,
                arm,
                ref,
                direction,
                smaller,
                late,
                states,
                plan,
                references.get(arm),
            )
    passed = all(x["passed"] for x in arms.values()) and not any(
        any(row.values()) for row in exact.values()
    )
    return {"passed": passed, "byteMismatches": exact, "arms": arms}
