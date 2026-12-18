"""R2346–2347. Compare prospective resolution with current state probabilities."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_alarm_assignment as prior
import rtm_carry_online_current_alarm_value as train
import torch

score, test = prior.score, prior.test
old = test.old


def make_rule(ctx, lock, inputs):
    _, held, total, cut = train.load(inputs)
    x = ctx[0]
    offset = ctx[5]["relationOff"]
    p = held.numpy()

    def projection(_x, v):
        return (p * v).sum(-1)

    data = score.validate(lock, x, offset, path=train.PATH, projection=projection)
    previous = score.validate(prior.LOCK, x, offset)
    with np.load(train.PATH) as f:
        assert str(f["pooling"]) == inputs
        same = score.weighted(x, f["tokens"][0])

    def rule(z, direct):
        extra, _ = test.screens(z, direct)
        extra["infoRule"] = old.decisions(total - cut)
        extra["currentSame"] = old.decisions(offset + 2 * np.tanh(same))
        for prefix, records in (("value", data), ("causes", previous)):
            for k, s in records.items():
                j = old.decisions(offset + 2 * np.tanh(s))
                if k == "relationOff":
                    np.testing.assert_array_equal(j, ctx[4][k])
                else:
                    extra[prefix + "_" + k] = j
        stats = {
            "cut": cut,
            "averageWeight": np.einsum("hpt,p->t", p.sum(-1), test.W).tolist(),
            "averageValue": np.einsum("hpt,p->t", total, test.W).tolist(),
        }
        for k in ("averageWeight", "averageValue"):
            stats[k] = [v / len(x) for v in stats[k]]
        return extra, stats

    return rule


def report(replay, lock, inputs):
    ctx = test.prepare(replay)
    rule = make_rule(ctx, lock, inputs)
    profile = test.evaluate(replay, ctx, "0.8B", test.LOCKS[0], rule, "value_internal")
    profile["checks"]["different"] = profile["gains"]["relationOff"]["changed"] >= 0.01
    profile["pass"] = all(profile["checks"].values())
    ref = train.PATH.with_name("rtm-autoresearch-2338-causes.json")
    assert score.model.sha(ref) == prior.REF
    original = json.loads(ref.read_text())["profiles"]["0.8B"]
    for k, b in original["brier"].items():
        assert abs(profile["brier"][k] - b) < 1e-13
    return {
        "run": 2347,
        "input": inputs,
        "source": lock,
        "draws": len(ctx[-1]),
        "profiles": {"0.8B": profile},
        "pass": profile["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(test.trial.prior.replay(), sys.argv[1], sys.argv[2])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
