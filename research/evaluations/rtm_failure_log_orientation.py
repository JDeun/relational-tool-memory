"""R5817. Counterbalance real exception sources and price one shared order check."""

from functools import cache
from numbers import Integral

import numpy as np
import rtm_failure_log_ceiling as ceiling

task, logs = ceiling.task, ceiling.logs
REG = "4bce7ca7038aa75f93801ebcfeed139c70924467"
DEST = ceiling.DEST.with_name("rtm-autoresearch-5817-failure-log-orientation.json")
Q = (0, 0.25, 0.5, 0.75, 0.9, 1)
COUNTS = (1, 2, 4, 8, 16)


def run(name, marker, reverse, strict):
    # Two separate inputs. In permissive mode a failed first operation
    # is allowed and the next operation supplies the visible failure.
    checks = (lambda: logs.first(name, True, marker), lambda: logs.second(name, marker))
    for stage, op in enumerate(checks[:: -1 if reverse else 1], start=1):
        try:
            op()
        except (*logs.ERRORS, TypeError) as exc:
            if stage == 1 and not strict:
                continue
            return stage, type(exc).__name__, str(exc), logs.redact(name, str(exc))
        raise ArithmeticError("Expected native failure")
    raise ArithmeticError("Missing exception")


def collect():
    records = []
    for name in logs.NAMES:
        for marker in logs.MARKERS:
            pair = []
            for reverse in (False, True):
                messages = []
                for strict in (False, True):
                    event = run(name, marker, reverse, strict)
                    if event[0] != 2 - int(strict):
                        raise ValueError("Stage inversion failed")
                    messages.append(event[1:])
                    records.append((name, marker, reverse, strict, *event))
                pair.append(messages)
            if pair[0] != pair[1][::-1] or pair[0][0][-1] == pair[0][1][-1]:
                raise ValueError("Expected indistinguishable reversed messages")
            # One extra run with a fixed known strict setting recovers the order.
            for reverse in (False, True):
                probe = run(name, "fir", reverse, True)[-1]
                if probe != pair[0][int(not reverse)][-1]:
                    raise ValueError("Order not recoverable on unseen probe")
    data = np.array(records, dtype=str)
    original = np.array(logs.collect(), dtype=str)
    np.testing.assert_array_equal(
        np.delete(data[data[:, 2] == "False"], 2, axis=1), original
    )
    return data


@cache
def population():
    return ceiling.population()[2:]


def likelihood(bit, trust):
    if not 0 <= trust <= 1:
        raise ValueError("Invalid order probability")
    match = 0.25 + 0.5 * trust
    return np.where(task.PAIRS[:, 0] == bit, match, 1 - match)


@cache
def risk(q, w):
    """Marginalize pipeline orientation before each decision. No cross-case feedback."""
    mass, prior = population()
    costs = np.zeros_like(mass)
    for bit in (0, 1):
        truth = prior * likelihood(bit, q)
        chance = truth.sum(-1)
        assumed = prior * likelihood(bit, w)
        assumed /= assumed.sum(-1, keepdims=True)
        action = task.choose(assumed)
        risk_by_action = task.law.prev.risk(truth / chance[:, None], assumed)
        costs += chance * risk_by_action[np.arange(len(mass)), action]
    return float(mass @ costs)


def decision(q, n):
    """Pay once before new logs arrive, or use the marginal belief for every case."""
    if not isinstance(n, Integral) or isinstance(n, bool) or n < 1:
        raise ValueError("Expected a positive number of cases")
    untreated = risk(q, q)
    checked = risk(1, 1) + task.FEE / n
    return int(checked < untreated), min(checked, untreated)


def report():
    rows = collect()
    costs = np.array([[risk(q, w) for w in (1, 0.5, 0, q)] for q in Q])
    decisions = np.array([[decision(q, n) for n in COUNTS] for q in Q])
    selected = decisions[..., 0].astype(np.uint8)
    expected = (
        np.max(abs(costs[:, 1] - costs[2, 3])) <= 1e-12,
        (costs[:, 3] <= costs[:, :3].min(-1) + 1e-12).all(),
        (selected[2] == [0, 0, 1, 1, 1]).all(),
    )
    np.testing.assert_allclose(costs[0, 3], costs[-1, 3], atol=1e-12, rtol=0)
    return (
        {
            "run": 5817,
            "registration": REG,
            "q": Q,
            "counts": COUNTS,
            "tools": logs.NAMES,
            "arms": ["reuse", "ignore", "reverse", "marginalize"],
            "fee": task.FEE,
            "costs": costs.tolist(),
            "paid": selected.tolist(),
            "passed": bool(all(expected)),
            "axes": "rows=[tool,input,reverse,strict,stage,exception,raw,redacted]; costs=q,arm; paid and minimum=q,count; check prior to independent decisions without pooling",
        },
        {"rows": rows, "costs": costs, "paid": selected, "minimum": decisions[..., 1]},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    task.save(DEST, *report())
