"""R893. Upper bound on any ranking conditional on a fixed receipt-opening rule."""

import json
from itertools import permutations

import numpy as np
import rtm_pair_trust_wait as wait
import torch

trial, b = wait.trial, wait.b


def block(mid, delta, times):
    assert mid.shape == delta.shape == (8, 8)
    eligible = mid.copy()
    eligible[:, -1] = True
    first, last = sorted(times[times < 8].tolist())
    tail = np.cumsum(delta[:, ::-1], axis=1)[:, ::-1]
    legal = []
    for i, k in permutations(range(8), 2):
        if not eligible[i, first] or not eligible[k, last]:
            continue
        # When the first slot is the only one used at that time, its choice was compulsory.
        if first < last:
            assert eligible[:, first].sum() == 1
        legal.append(float(tail[i, first] + tail[k, last]))
    chosen = np.flatnonzero(times < 8)
    assert len(legal) > 0 and len(chosen) == 2
    forced = chosen[times[chosen] < last]
    candidate = eligible[:, last].copy()
    candidate[forced] = False
    solution = tail[forced, times[forced]].sum() + np.sort(tail[candidate, last])[-(2 - len(forced)) :].sum()
    np.testing.assert_allclose(solution, max(legal), atol=1e-12, rtol=0)
    any_time = np.sort(tail.max(-1))[-2:].sum()
    actual = float(tail[chosen, times[chosen]].sum())
    assert any_time + 1e-12 >= solution and solution + 1e-12 >= actual
    return [actual, float(solution), float(any_time)], len(legal) > (2 if first == last else 1)


def assess(x, t, y, ref):
    r, off, on, p = trial.choice.decode(x)
    middle = (0.2 <= r) & (r <= 0.8)
    rank = r * (1 - r) * (on - off) ** 2
    times = wait.schedule(middle, rank)
    assert times.tolist() == ref["schedules"]["wait"]["times"]
    baseline = (p - y) ** 2
    delta = baseline - (np.where(t[:, None], on, off) - y) ** 2
    rows = [block(middle[i : i + 8], delta[i : i + 8], times[i : i + 8]) for i in range(0, 128, 8)]
    actual, best, free = baseline.mean() - np.sum([v for v, _ in rows], axis=0) / y.size
    np.testing.assert_allclose(actual, ref["brier"]["wait"], atol=1e-12, rtol=0)
    gains = {k: float(ref["brier"][k] - best) for k in ("wait", "removed")}
    for k in wait.models:
        assert ref["brier"][k] + 1e-12 >= best
    return {
        "bestWithin": float(best),
        "bestFree": float(free),
        "gainFreeVsWait": float(actual - free),
        "gainWithin": gains,
        "blocksWithChoice": sum(flag for _, flag in rows),
        "belowThreshold": min(gains.values()) < 0.0005,
    }


def run():
    x, t, y = wait.error.data()
    saved = json.loads((trial.ROOT / "rtm-autoresearch-892-wait.json").read_bytes())
    panels = {n: assess(x[i], t[i], y[i], saved["panels"][n]) for i, n in enumerate(wait.error.names)}
    return {
        "run": 893,
        "usesHeldLabels": True,
        "heldTargets": 3072,
        "newTargets": 0,
        "panels": panels,
        "closeFixedRanking": any(p["belowThreshold"] for p in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(run())
