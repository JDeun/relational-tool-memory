"""R2374–2375. Evaluate original-rule information using one delayed check."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_alarm_rule_fit as train
import rtm_carry_online_current_alarm_signed_score as prior
import torch

test, old = prior.test, prior.old
REF = "60917195d785e74fba44b0ad4555d76a0802f8f3b170fa769edbe27687756364"


def make_rule(ctx, ref, lock, source):
    base = prior.make_rule(
        ctx, prior.previous.read("2356-calibration", ref["reference"]), ref["source"]
    )
    _, d, total, cut = train.load(source)
    data = prior.projected(ctx, lock, d.numpy(), train.PATH, source)

    def rule(z, direct):
        extra, stats = base(z, direct)
        stats["oldRuleCut"] = cut
        extra["oldRuleValue"] = old.decisions(total - cut)
        for k, s in data.items():
            j = old.decisions(z[1] + 2 * np.tanh(s))
            if k == "relationOff":
                np.testing.assert_array_equal(j, ctx[4][k])
            else:
                extra["rule_" + k] = j
        return extra, stats

    return rule


def report(replay, lock, source):
    ref = prior.previous.read("2368-signed", REF)
    ctx = test.prepare(replay)
    rule = make_rule(ctx, ref, lock, source)
    p = test.evaluate(replay, ctx, "0.8B", test.LOCKS[0], rule, "rule_internal")
    p["checks"]["different"] = p["gains"]["relationOff"]["changed"] >= 0.01
    p["pass"] = all(p["checks"].values())
    for k, b in ref["profiles"]["0.8B"]["brier"].items():
        assert abs(p["brier"][k] - b) < 1e-13
    return {
        "run": 2375,
        "input": source,
        "source": lock,
        "reference": REF,
        "draws": len(ctx[-1]),
        "profiles": {"0.8B": p},
        "pass": p["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(test.trial.prior.replay(), sys.argv[1], sys.argv[2])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
