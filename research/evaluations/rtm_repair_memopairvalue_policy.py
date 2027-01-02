"""R7710. Spend two verifications together only when the two-step value is larger."""

import numpy as np
import rtm_repair_memodrift_policy as model
import rtm_repair_memopolar_data as src
from rtm_repair_memocaution_policy import regime
from rtm_repair_memodepend_policy import execute

io, PINS = src.io, src.PINS
REG = "4dcfcd594605c868102feccb02a3fc16b90852f0"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopairvalue-{label}.json"


DEST = file(7710, "policy")
METHODS = ("pair value", "alternate MAP", "alternate last", "double", "alternate 5/8")
BITS = model.BITS


def simulate():
    rng = np.random.Generator(np.random.PCG64(771001))
    cases = []
    for p in (0.1, 0.2, 0.35, 0.05, 0.15, 0.30, 0.40):
        for c in regime(p):
            q = np.stack((1 - 2 * p + c, p - c, p - c, c), 1)
            np.testing.assert_allclose(q @ BITS, p)
            a = rng.integers(0, 4, size=256)
            u = rng.random((256, 64))
            delta = (u[..., None] >= q.cumsum(-1)[None, :, :3]).sum(-1)
            b = a[:, None] ^ np.bitwise_xor.accumulate(delta, axis=1)
            cases.append((p, c, BITS[a], BITS[b]))
    return tuple(map(np.stack, zip(*cases, strict=True)))


def advance(state):
    prior = (15 * state + state.mean(1, keepdims=True)) / 16
    return np.einsum("nki,kij->nkj", prior, model.TRANSITION)


def condition(state, side, observed):
    out = state * (BITS[None, :, side] == observed[:, None])[:, None, :]
    denom = out.sum((1, 2), keepdims=True)
    if not (denom > 0).all():
        raise ArithmeticError("Impossible observation")
    return out / denom


def values(state, forecast):
    # Marginalize the next observation. Each possible right answer is
    # paired with whichever left answer maximizes the joint mass.
    now = state.sum(1).max(-1)
    later = forecast.sum(1).reshape(-1, 2, 2).max(1).sum(1)
    unchanged = forecast.sum(2) @ model.LAW[:, 0]
    return np.column_stack((now + later, 1 + unchanged))


def best(state, side, last):
    yes = state.sum(1) @ BITS[:, side]
    return np.where(abs(yes - 0.5) <= 1.0e-12, last, yes > 0.5)


def active(start, stream):
    n, times = stream.shape[:2]
    if times % 2:
        raise ValueError("Expected complete pairs")
    state = np.repeat(np.eye(4)[start @ np.array([2, 1])][:, None] / 3, 3, axis=1)
    chosen = np.empty_like(stream)
    last = start.copy()
    trace = np.full_like(stream, -1)
    expected = np.empty((n, times // 2, 2))
    for t in range(0, times, 2):
        # The left value is revealed before deciding whether to inspect the right.
        trace[:, t, 0] = last[:, 0] = stream[:, t, 0]
        state = condition(advance(state), 0, last[:, 0])
        condition_at_left = state
        forecast = advance(state)
        val = values(state, forecast)
        expected[:, t // 2] = val
        both = val[:, 1] > val[:, 0] + 1.0e-12
        chosen[:, t, 0] = last[:, 0]
        chosen[:, t, 1] = best(state, 1, last[:, 1])
        trace[both, t, 1] = last[both, 1] = stream[both, t, 1]
        chosen[both, t, 1] = last[both, 1]
        # The second step always advances the hidden state, even without a probe.
        state = forecast
        if both.any():
            # State just verified in full: condition on right *before* advancing.
            checked = condition_at_left[both]
            state[both] = advance(condition(checked, 1, last[both, 1]))
        trace[~both, t + 1, 1] = last[~both, 1] = stream[~both, t + 1, 1]
        if (~both).any():
            state[~both] = condition(state[~both], 1, last[~both, 1])
        chosen[:, t + 1] = last
        chosen[~both, t + 1, 0] = best(state[~both], 0, last[~both, 0])
    return chosen, trace, expected


def compare(start, truth):
    n, times = truth.shape[:2]
    if not np.isin(truth, (0, 1)).all() or truth.shape != (n, times, 2):
        raise ValueError("Invalid version")
    chosen, trace, value = active(start, truth)
    single = np.full_like(trace, -1)
    single[:, ::2, 0] = truth[:, ::2, 0]
    single[:, 1::2, 1] = truth[:, 1::2, 1]
    seen = single.max(-1)
    alt, prob, _ = model.filter_path(start, seen, 1 / 16)
    hold = np.empty_like(alt)
    cautious = np.empty_like(alt)
    last = start.copy()
    for t in range(times):
        i = t % 2
        last[:, i] = seen[:, t]
        hold[:, t] = last
        cautious[:, t] = last
        other = 1 - i
        cautious[:, t, other] ^= (
            np.where(last[:, other], 1 - prob[:, t], prob[:, t]) > 0.625 + 1e-12
        )
    joint = np.full_like(trace, -1)
    joint[:, ::2] = truth[:, ::2]
    pick = np.stack(
        (chosen, alt, hold, np.repeat(joint[:, ::2], 2, axis=1), cautious), axis=2
    )
    audit = np.stack((trace, single, single, joint, single), axis=2)
    double = audit[:, ::2, :, 1] != -1
    flags = audit != -1
    np.testing.assert_array_equal(flags[:, ::2].sum(-1) + flags[:, 1::2].sum(-1), 2)
    np.testing.assert_array_equal(pick[flags], audit[flags])
    return pick, double, audit, value


def policy(d, items):
    responses = execute(items)
    np.testing.assert_array_equal(responses, d["runs"][:, :, 0])
    if (responses[..., 1] == responses[..., 2]).any():
        raise ValueError("Ambiguous verification")
    rate, joint, start, truth = simulate()
    picks, double, observed, values_ = map(
        np.stack,
        zip(*(compare(a, b) for a, b in zip(start, truth, strict=True)), strict=True),
    )
    return {
        "rate": rate,
        "joint": joint,
        "start": start,
        "truth": truth,
        "pick": picks,
        "double": double,
        "observed": observed,
        "values": values_,
        "responses": responses,
        "methods": np.array(METHODS),
    }


def report():
    return {
        "run": 7710,
        "registration": REG,
        "sources": [PINS[7704]],
        "layout": "49 settings, 256 paths, 64 steps, five strategies, two tools. Observed contains only actual version indices in the saved old-input response table and -1 otherwise. Values by pair for 1+1 then 2+0.",
    }, policy(io.load(src.DEST, PINS[7704]), src.factories())


if __name__ == "__main__":
    io.save(DEST, *report())
