"""R4937. Audit the earlier odds experiment against the strictly causal clock."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_odds_forecasts as strict
import rtm_carry_online_budget_reply_odds as original
import torch

SOURCE = "91ae4c7c0726b5d3afbac5b20059aeb65996dcb8c19ad81b90d74425f5cf73b9"


def report():
    path = strict.ROOT / "rtm-autoresearch-4832-reply-odds.json"
    assert strict.pred.sha(path) == SOURCE
    ref = json.loads(path.read_text())
    prefix = original.prior.fit.route.prior.trace.prefix
    audit = prefix.audit
    calls = []

    def check(pred, steps, flips):
        if pred.shape[-1] == len(original.METHODS) and pred.ndim == 4:
            early = np.arange(64) < (steps[:, 5] + 2)[:, None, None]
            a = pred[..., original.METHODS.index("first")]
            diffs = np.where(early[..., None], pred - a[..., None], 0)
            calls.append((int(np.count_nonzero(diffs)), float(abs(diffs).max())))
        return audit(pred, steps, flips)

    with (
        patch.object(original, "scaling", strict.scales),
        patch.object(prefix, "audit", check),
    ):
        current = original.report()
    assert len(calls) == 30
    assert ref["seeds"] == list(current["seeds"])
    assert len(current["tests"]) == 240
    means = max(
        float(abs(np.asarray(val) - ref["rows"][k]).max())
        for k, val in current["rows"].items()
    )
    bounds = max(
        abs(v["lower"] - ref["tests"][k]["lower"]) for k, v in current["tests"].items()
    )
    return {
        "source": SOURCE,
        "run": 4937,
        "checks": calls,
        "maxGainDifference": means,
        "maxBoundDifference": bounds,
        "sameDecision": all(
            json.loads(json.dumps(current[k])) == ref[k]
            for k in ("losses", "pass", "positive", "wins")
        ),
        "strict": current,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
