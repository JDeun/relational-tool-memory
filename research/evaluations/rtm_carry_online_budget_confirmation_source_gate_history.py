"""R5756. Choose a frozen write using only work completed before each request."""

from collections import deque
from heapq import heappop, heappush

import numpy as np
import rtm_carry_online_budget_confirmation_source_gate_history_audit as independent
import rtm_carry_online_budget_confirmation_source_gate_limit as limit

gate = limit.gate
score = limit.score
REG = "876cd9d5e865572c2db75d570026c57b1766539d"
DEST = score.path(5756, "gate_history")
ARMS = ("history", "baseline", "zero", "hidden", "half", "one")
KEYS = (
    "run",
    "registration",
    "inputDigest",
    "arms",
    "names",
    "seeds",
    "fields",
    "margin",
    "fee",
)


def decide(ids, start, duration, pr, costs):
    n = len(start)
    if (
        any(x.shape != (n,) for x in (ids, start, duration, pr))
        or len(np.unique(ids)) != n
        or (np.diff(start) < 0).any()
        or (duration <= 0).any()
        or pr.dtype.kind != "b"
        or costs.shape != (n, 2, 3, 3)
        or not np.isfinite(costs).all()
    ):
        raise ValueError("Invalid chronological input")
    pending = []
    all_done = deque(maxlen=32)
    typed = [deque(maxlen=32) for _ in range(2)]
    history = np.full((n, 32), -1, dtype=np.int64)
    choices = np.zeros((n, 2, 3), dtype=np.int64)
    source = np.zeros(n, dtype=np.int64)
    for i, t in enumerate(start):
        while pending and pending[0][0] < t:
            _, _, j = heappop(pending)
            typed[int(pr[j])].appendleft(j)
            all_done.appendleft(j)
        same = typed[int(pr[i])]
        prior = same if len(same) >= 8 else all_done
        history[i, : len(prior)] = list(prior)
        if len(prior) >= 8:
            source[i] = 2 if prior is same else 1
            choices[i] = costs[list(prior)].sum(axis=0).argmin(axis=-1)
        heappush(pending, (int(t) + int(duration[i]), int(ids[i]), i))
    return history, choices, source


def report():
    score.source.prev.verify(gate.DEST, limit.LOCK)
    v = gate.replay.load_flow(gate.replay.SOURCES[:2])
    with np.load(gate.DEST.with_suffix(".npz")) as f:
        np.testing.assert_array_equal(f["research_ids"], v["ids"])
        np.testing.assert_array_equal(f["arms"], gate.metrics.ARMS)
        np.testing.assert_array_equal(f["fields"], score.loss.FIELDS)
        stored = f["research_values"]
        p = f["research_probs"]
        names, seeds = f["names"].tolist(), f["seeds"].tolist()
    values = score.loss.score(p, v["y"])
    np.testing.assert_allclose(stored, values, rtol=0, atol=1e-12)
    arms = gate.metrics.ARMS
    options = np.take(values, [arms.index(k) for k in limit.ARMS], axis=3)
    args = (v["ids"], v["start"], v["duration"], v["pr"], options[..., 0])
    history, choices, source = decide(*args)
    checked = independent.audit(*args, history, choices)
    if checked != len(history):
        raise AssertionError("Incomplete audit")
    selected = np.take_along_axis(options, choices[..., None, None], axis=3)
    results = np.concatenate(
        [selected, np.take(values, [arms.index(k) for k in ARMS[1:]], axis=3)], axis=3
    )
    diff = results[:, :, :, 1:, 0] - results[:, :, :, :1, 0]
    ci = score.loss.bootstrap(diff, v["start"])
    wins = (diff.mean(0) >= limit.MARGIN) & (ci[..., 0] > 0)
    passed = wins[..., :2].all(axis=-1)
    counts = np.stack([(choices == i).sum(0) for i in range(3)], axis=-1)
    summary = {
        "means": results.mean(0),
        "difference": diff.mean(0),
        "interval": ci,
        "wins": wins,
        "passes": passed,
        "counts": counts,
        "sources": np.bincount(source, minlength=3),
    }
    doc = {
        "run": 5756,
        "registration": REG,
        "inputDigest": limit.LOCK,
        "arms": ARMS,
        "names": names,
        "seeds": seeds,
        "fields": score.loss.FIELDS,
        "margin": limit.MARGIN,
        "fee": score.loss.FEE,
        "sourcesLocked": gate.replay.SOURCES[:2],
        "checked": checked,
        "hours": len(np.unique(v["start"] // 3600)),
        "passed": bool(passed.all()),
        "passesCount": int(passed.sum()),
        "axes": {
            "results": "row, backbone, seed, arm, field",
            "sources": "cold, pooled, matching request type",
            "counts": "backbone, seed, zero/half/one",
            "interval": "other arm minus history cost by backbone and seed",
            "history": "row indices descending completion then ID, padding -1",
            "costs": "three archived reads per completed row for feedback; one action per chosen prediction",
        },
        **{k: a.tolist() for k, a in summary.items()},
    }
    raw = {k: v[k] for k in ("ids", "start", "duration", "pr", "y")}
    raw.update(
        results=results,
        choices=choices,
        history=history,
        source=source,
        costs=options[..., 0],
        **summary,
    )
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    score.source.store_results(*report(), DEST, KEYS)
