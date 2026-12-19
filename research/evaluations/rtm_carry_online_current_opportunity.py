"""R2256–2259. Timing coverage vs direct value, on development histories only."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_scalar as scalar
import torch

data = scalar.data
trial = data.trial
review = scalar.previous.review
NAMES = ("threshold", *(f"slot{i + 1}" for i in range(8)))


def schedule(steps, flips, threshold):
    fixed = np.broadcast_to(np.arange(8)[:, None, None], (8, *flips.shape))
    choices = np.concatenate([threshold[None], fixed])
    start = np.where(choices < 0, 64, steps[np.arange(len(steps))[:, None], choices])
    return choices, start


def opportunities(base, q, start, choices, flips):
    due = (np.arange(64) >= start[..., None] + 2) & (choices[..., None] >= 0)
    wrong = ((flips >> choices.clip(min=0)) & 1).astype(bool)
    use = due & ~wrong[..., None]
    return use, use & (abs(q - base) > 1e-12)


def replay():
    doc = data.load(scalar.LOCK)
    _, test, _, cut = data.anchor.load(data.REWARD)
    saved = trial.decisions()
    steps, flips = saved["steps"], saved["flips"]
    threshold, lag, wrong = data.select(test.numpy(), cut, steps, flips)
    np.testing.assert_array_equal(threshold, doc["test_choices"])
    assert cut == doc["cut"]
    choices, start = schedule(steps, flips, threshold)
    np.testing.assert_array_equal(lag, np.arange(64) - start[0, ..., None] - 2)
    saved.update(choices=choices, start=start)
    result = trial.replay(saved, trial.DECISIONS)
    q = result["forecast"][1]
    base = doc["test_base"]
    np.testing.assert_allclose(q[0], doc["test_keep"], atol=1e-12, rtol=0)
    use, possible = opportunities(base, q, start, choices, flips)
    np.testing.assert_array_equal(use[0], doc["test_use"])
    np.testing.assert_array_equal(use[0], (lag >= 0) & ~wrong[..., None])
    assert not (possible[0] & ~possible[1:].any(0)).any()
    return base, q, possible, start, cut, result["errors"]


def coverage(possible, mask):
    active = possible & mask[:, None, :]
    return {
        "histories": int(active.any((1, 2)).sum()),
        "weightedRequests": float((active.sum(-1) @ scalar.WEIGHT).sum()),
    }


def report():
    base, q, possible, start, cut, errors = replay()
    raw, masks = review.previous.risks(np.concatenate([q, base[None]]))
    cost = review.paid(raw[None, :-1], start)[0]
    gain = raw[-1] - raw[:-1]
    net = raw[-1] - cost
    rate = ((start < 64) @ scalar.WEIGHT).mean(-1)
    np.testing.assert_allclose(
        gain.mean((1, 2, 3)) - net.mean((1, 2, 3)),
        rate * review.PRICE / 64,
        atol=1e-14,
        rtol=0,
    )
    rows = {}
    for k in ("all", "returnedRule"):
        m = masks[k]
        flat = m.reshape(384, 64)
        assert flat.sum() == {"all": 24576, "returnedRule": 1423}[k]
        union = coverage(possible[1:].any(0), flat)
        rows[k] = {
            "requests": int(m.sum()),
            "histories": int(flat.any(-1).sum()),
            "union": union,
        }
        for i, name in enumerate(NAMES):
            item = coverage(possible[i], flat)
            item["gain"] = float(gain[i][m].mean())
            if k == "all":
                item["rate"] = float(rate[i])
                item["net"] = float(net[i].mean())
            rows[k][name] = item
        avg = {
            key: float(np.mean([rows[k][n][key] for n in NAMES[1:]]))
            for key in rows[k]["threshold"]
        }
        np.testing.assert_allclose(
            avg["gain"], gain[1:].mean(0)[m].mean(), atol=1e-14, rtol=0
        )
        rows[k]["uniformExpectation"] = avg
    return {
        "run": 2259,
        "source": scalar.LOCK,
        "decisions": trial.DECISIONS,
        "threshold": cut,
        "price": review.PRICE,
        "auditPaths": len(errors),
        "auditMax": float(errors.max()),
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report()
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
