"""R2028. Separate sign coverage from choosing a useful correction direction."""

import json
import sys

import numpy as np
import rtm_carry_delivery_reliability_router as router
import torch

reuse = router.reuse
REFERENCE = reuse.REFERENCE.with_name("rtm-autoresearch-2024-reliability-router.json")


def direction(signal, keep, state, y):
    z, a, b = np.moveaxis(state, -1, 0)
    sign = np.sign(signal)

    def gain(step):
        change = (b - a) * router.ranges.change(z, step)
        return change * (2 * (y - keep) - change)

    pos = (sign > 0).any(0)
    neg = (sign < 0).any(0)
    both = pos & neg
    one = pos ^ neg
    free = gain(np.sign((y - 0.5) * (b - a)))
    bidirectional = free * both
    actions = gain(sign)
    hard = actions.max(0).clip(min=0)
    single = hard * one
    expected = bidirectional + 0.5 * free * one
    np.testing.assert_allclose(hard, bidirectional + single, rtol=0, atol=2e-14)
    reversed_ceiling = gain(-sign).max(0).clip(min=0)
    np.testing.assert_allclose(
        expected, 0.5 * (hard + reversed_ceiling), rtol=0, atol=2e-14
    )
    consensus = np.where((sign == sign[0]).all(0), sign[0], 0)
    return {
        "bidirectional": bidirectional,
        "one": single,
        "oracle": hard,
        "symmetric": expected,
        "excess": hard - expected,
        "allAgree": gain(consensus),
        "first": actions[0],
        "reuse": actions[1],
        "current": actions[2],
    }


def report(lock):
    assert reuse.trial.sha(REFERENCE) == lock
    old = json.loads(REFERENCE.read_text())
    _, _, _, _, s, keep, state = reuse.restore(old["source"])
    y, masks = reuse.trial.trial.evidence()
    draws = reuse.trial.prior.paired.draws()
    rows = {}
    for k, name in enumerate(reuse.NAMES):
        values = direction(s[:, k], keep, state, y)
        panels = reuse.trial.trial.average(np.stack(list(values.values())), reuse.W)
        result = {}
        for key, delta in zip(values, panels, strict=True):
            row = {"panels": delta.mean((1, 2)).tolist()}
            if key in ("excess", "allAgree", "first", "reuse", "current"):
                row["gain"] = reuse.trial.prior.paired.estimate(
                    delta, draws, masks["all"]
                )
            result[key] = row
        np.testing.assert_allclose(
            result["oracle"]["panels"],
            old["rows"][name]["direction"],
            atol=1e-12,
            rtol=0,
        )
        rows[name] = result
    main = rows["internal"]
    share = np.array(main["bidirectional"]["panels"]) / main["oracle"]["panels"]
    return {
        "run": 2028,
        "development": True,
        "source": lock,
        "newTargets": 0,
        "rows": rows,
        "share": share.tolist(),
        "predictionMet": bool(
            share.min() >= 0.5 and min(main["allAgree"]["panels"]) < 0
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
