"""Validate realized cooperation and cross policies in the same synthetic worlds.

No realized outcome or reference probability is an argument to the planner.
Potential outcomes are indexed only after the conditional tables are fixed.
"""

from dataclasses import dataclass

import numpy as np
from crew_policy import score_policy, solve


def _codes(value, shape, maximum):
    a = np.asarray(value)
    if (
        a.shape != shape
        or a.dtype.kind not in "biu"
        or (a < 0).any()
        or (a > maximum).any()
    ):
        raise ValueError("Invalid outcome or action codes")
    return a.astype(np.intp, copy=False)


def _law(record):
    return tuple(np.asarray(record[name]) for name in ("r", "y", "z"))


@dataclass(frozen=True)
class _World:
    group: np.ndarray
    costs: np.ndarray
    reply: np.ndarray
    first: np.ndarray
    second: np.ndarray
    oracle: tuple

    @classmethod
    def load(cls, payload):
        b = len(payload["group"])
        if not b or b % 4:
            raise ValueError("Expected a nonempty batch divisible by four")
        group = _codes(payload["group"], (b,), 3)
        if not (np.bincount(group, minlength=4) > 0).all():
            raise ValueError("Each group must be represented")
        costs = np.asarray(payload["costs"])
        if costs.shape != (b, 3):
            raise ValueError("Expected three costs per world")
        return cls(
            group,
            costs,
            _codes(payload["reply"], (b, 3), 1),
            _codes(payload["first"], (b, 3), 1),
            _codes(payload["second"], (b, 3, 2), 1),
            _law(payload["oracle"]),
        )

    def play(self, policy):
        a, f, g = policy
        idx = np.arange(len(a))
        reply = self.reply[idx, a]
        x = f[idx, a, reply]
        y = self.first[idx, a]
        last = g[idx, a, reply, y, x]
        z = self.second[idx, a, x]
        return np.column_stack((a, reply, x, y, last, z))

    def validate(self, record):
        r, y, z = _law(record)
        a, f, g, _ = solve(r, y, z, self.costs)
        policy = (a, f, g)
        trace = _codes(record["trace"], (len(a), 6), 2)
        if not np.array_equal(self.play(policy), trace):
            raise ValueError("Trajectory differs from optimal policy or environment")
        return policy, trace

    def metrics(self, law, policy, trace):
        r, y, z = law
        a, reply, x, old, last, new = trace.T
        b = np.arange(len(a))
        first = (x != old).astype(int)
        second = (last != new).astype(int)
        both = first * second
        cost = self.costs[b, a].astype(float)
        return {
            "first": first,
            "second": second,
            "both": both,
            "cost": cost,
            "net": first + second + both - cost,
            "expected": score_policy(*self.oracle, self.costs, *policy),
            "watch": a == 0,
            "check": a == 1,
            "handoff": a == 2,
            "nll_r": _loss(r[b, a], reply),
            "nll_y": _loss(y[b, a, reply], old),
            "nll_z": _loss(z[b, a, reply, old, x], new),
        }

    def summarize(self, metrics):
        masks = {"all": np.ones(len(self.group), dtype=bool)}
        for i in range(4):
            masks["group" + str(i)] = self.group == i
            masks["omit" + str(i)] = self.group != i
        result = {}
        for name, mask in masks.items():
            total = {"cases": int(mask.sum())}
            for key, values in metrics.items():
                rows = values[mask]
                total[key] = (
                    rows.mean() if key.startswith("nll_") else rows.sum()
                ).item()
            result[name] = total
        return result


def _loss(p, observed):
    return -np.log(np.maximum(np.where(observed == 1, p, 1.0 - p), 1e-15))


def _equal(a, b):
    # Require exact probability agreement even in unobserved branches.
    same = np.ones(len(a["trace"]), dtype=bool)
    for k in ("r", "y", "z", "trace"):
        equal = np.equal(a[k], b[k])
        same &= equal.reshape(len(same), -1).all(axis=1)
    return same


def _both(trace):
    return (trace[:, 2] != trace[:, 3]) & (trace[:, 4] != trace[:, 5])


def score(payload):
    """Audit each method on its own chosen trajectory. Losses are means in nats."""
    world = _World.load(payload)
    result = {}
    for name, record in payload["methods"].items():
        policy, trace = world.validate(record)
        metrics = world.metrics(_law(record), policy, trace)
        branches = {
            key: world.validate(record[key])[1]
            for key in ("edit", "undo", "redo")
            if key in record
        }
        if "undo" in branches:
            metrics["undo_equal"] = _equal(record, record["undo"])
        if "edit" in branches:
            edited = branches["edit"]
            lost = _both(trace) & ~_both(edited)
            metrics.update(
                edited_action=trace[:, 0] != edited[:, 0],
                edited_trace=(trace != edited).any(axis=1),
                edited_lost=lost,
                edited_gained=~_both(trace) & _both(edited),
            )
            if "undo" in branches:
                metrics["recovered"] = lost & _both(branches["undo"])
            if "redo" in branches:
                metrics["redo_equal"] = _equal(record["edit"], record["redo"])
        result[name] = world.summarize(metrics)
    return result


def cross(payload, selector, reader, after_first=False):
    """Fix the selector's communication and optionally F. Re-evaluate downstream.

    The three log scores use the forecasts of the corresponding decision
    provider. A changed F can alter Z even if a, R and Y remain the same.
    """
    world = _World.load(payload)
    left = payload["methods"][selector]
    right = payload["methods"][reader]
    (a, early, _), _ = world.validate(left)
    (_, later, g), _ = world.validate(right)
    policy = (a, early if after_first else later, g)
    trace = world.play(policy)
    law = (_law(left)[0], _law(left if after_first else right)[1], _law(right)[2])
    return world.summarize(world.metrics(law, policy, trace))
