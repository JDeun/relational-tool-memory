"""R7692. Alternating one old-input probe at a time, with hidden version dynamics."""

import numpy as np
import rtm_repair_memofactor_data as src

io, PINS = src.io, src.PINS
REG = "32a5e598d7900e29af1258ce63a4649e7e0414b4"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodrift-{label}.json"


DEST = file(7692, "policy")
WAYS = ("hazard 1/16", "constant regime", "hold", "known regime", "joint switches")
BITS = np.array(list(np.ndindex(2, 2)), dtype=np.int8)
# Flip neither, right, left, both, by regime.
LAW = np.array([[15, 5, 5, 0], [16, 4, 4, 1], [20, 0, 0, 5]]) / 25
TRANSITION = LAW[:, np.bitwise_xor.outer(np.arange(4), np.arange(4))]


def generate():
    rng = np.random.Generator(np.random.PCG64(769201))
    schedule = np.repeat(np.array([2, 1, 0, 2, 2], np.int8)[:, None], 64, axis=1)
    schedule[3, 32:] = 1
    schedule[4, 24:48] = 0
    start = []
    truth = []
    for row in schedule:
        seed = rng.integers(0, 4, size=512, dtype=np.int64)
        draw = rng.random((512, 64))
        code = (draw[..., None] >= LAW[row].cumsum(-1)[None]).sum(-1)
        state = seed[:, None] ^ np.bitwise_xor.accumulate(code, axis=1)
        start.append(BITS[seed])
        truth.append(BITS[state])
    return schedule, np.stack(start), np.stack(truth)


def probe(d, items, truth):
    """Return only the observed versions. Every scenario uses the same draw for all tasks."""
    if (
        len(items) != 64
        or truth.shape != (5, 512, 64, 2)
        or not np.isin(truth, (0, 1)).all()
    ):
        raise ValueError("Bad probe stream")
    seen = np.full(truth.shape[:-1], -1, np.int8)
    calls = np.zeros((64, 2, 2), np.int64)
    for i, (_, pair, a, _, b, _) in enumerate(items):
        for side, args in enumerate((a, b)):
            text, past, alternate = d["runs"][i, side, 0]
            if text != repr(args) or past == alternate:
                raise ValueError("Ambiguous source")
            decode = {str(past): 0, str(alternate): 1}
            # Each deterministic call depends only on this point's backend and old input.
            selected = truth[:, :, side::2, side]
            measured = np.fromiter(
                (decode[repr(pair[j](*args))] for j in selected.flat),
                np.int8,
                count=selected.size,
            ).reshape(selected.shape)
            calls[i, side] = np.bincount(measured.ravel(), minlength=2)
            if i == 0:
                seen[:, :, side::2] = measured
            else:
                np.testing.assert_array_equal(seen[:, :, side::2], measured)
    if not (calls.sum((1, 2)) == seen.size).all():
        raise ValueError("Unequal checks")
    return seen, calls


def filter_path(start, seen, hazard, known=None, shared=False):
    n, times = seen.shape
    last = start.copy()
    hist = np.eye(4)[start @ np.array([2, 1])]
    state = np.broadcast_to(hist[:, None] / 3, (n, 3, 4)).copy()
    selected = np.empty((n, times, 2), np.int8)
    belief = np.zeros((n, times))
    weights = np.zeros((n, times, 3))
    for t in range(times):
        side = t % 2
        other = 1 - side
        last[:, side] = seen[:, t]
        if shared or known is not None:
            env = 2 if shared else known[t]
            switched = np.zeros_like(state)
            switched[:, env] = state.sum(1)
        else:
            switched = (1 - hazard) * state + hazard * state.mean(1, keepdims=True)
        state = np.einsum("nka,kab->nkb", switched, TRANSITION)
        state *= (BITS[None, :, side] == seen[:, t, None])[:, None, :]
        mass = state.sum((1, 2))
        if not (mass >= 0.2 - 1e-12).all():
            raise ArithmeticError("Single observation always has support")
        state /= mass[:, None, None]
        w = state.sum(2)
        p = state.sum(1) @ BITS[:, other]
        selected[:, t] = last
        selected[:, t, other] = np.where(abs(p - 0.5) <= 1e-12, last[:, other], p > 0.5)
        belief[:, t] = p
        weights[:, t] = w
    return selected, belief, weights


def predictions(start, seen, regime):
    n, times = seen.shape
    if (
        start.shape != (n, 2)
        or not np.isin(start, (0, 1)).all()
        or not np.isin(seen, (0, 1)).all()
    ):
        raise ValueError("Invalid observations")
    hold = np.empty((n, times, 2), np.int8)
    last = start.copy()
    for t in range(times):
        last[:, t % 2] = seen[:, t]
        hold[:, t] = last
    forecast = hold[:, np.arange(times), 1 - np.arange(times) % 2] * 0.6 + 0.2
    a = filter_path(start, seen, 1 / 16)
    b = filter_path(start, seen, 0.0)
    # Only this comparator receives the otherwise hidden schedule.
    c = filter_path(start, seen, 0.0, known=regime)
    d = filter_path(start, seen, 0.0, shared=True)
    choices = np.stack([a[0], b[0], hold, c[0], d[0]], 2)
    probability = np.stack([a[1], b[1], forecast, c[1], d[1]], 2)
    return choices, probability, np.stack([a[2], b[2]], 2)


def policy(d, items):
    regime, start, truth = generate()
    seen, calls = probe(d, items, truth)
    pick, prob, posterior = map(
        np.stack,
        zip(
            *(predictions(*row) for row in zip(start, seen, regime, strict=True)),
            strict=True,
        ),
    )
    return {
        "regime": regime,
        "start": start,
        "truth": truth,
        "seen": seen,
        "calls": calls,
        "pick": pick,
        "prob": prob,
        "posterior": posterior,
        "methods": np.array(WAYS),
    }


def report():
    d = io.load(src.DEST, PINS[7686])
    return {
        "run": 7692,
        "registration": REG,
        "sources": [PINS[7686]],
        "layout": "Scenario, trajectory, step, method and tool. One old-input call per task per step. Probability concerns the hidden side. Posterior covers the two learning methods. Version draws are simulated.",
    }, policy(d, src.factories())


if __name__ == "__main__":
    io.save(DEST, *report())
