"""R2367–2368. Isolating the sign of a predicted correction at matched review cost."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_alarm_signed as train
import rtm_carry_online_current_alarm_simplex_score as previous
import torch

prior, test, fit = previous.prior, previous.test, train.fit
old = test.old


def projected(ctx, lock, d, path, source):
    def projection(_x, v):
        return (v * d).sum(-1)

    data = prior.score.score.validate(
        lock, ctx[0], ctx[5]["relationOff"], path=path, projection=projection
    )
    with np.load(path) as f:
        assert str(f["pooling"]) == source
        raw = f["tokens"][0]
    data["reverse"] = -data["internal"]
    data["absolute"] = (raw * abs(d)).sum(-1)
    return data


def make_rule(ctx, ref, lock):
    base = prior.make_rule(ctx, prior.verify(ref["source"]))
    d = train.direction.load(train.SOURCE)[1].numpy()
    data = projected(ctx, lock, d, train.PATH, train.SOURCE)

    def rule(z, direct):
        extra, stats = base(z, direct)
        for k, s in data.items():
            j = old.decisions(z[1] + 2 * np.tanh(s))
            if k == "relationOff":
                np.testing.assert_array_equal(j, ctx[4][k])
            else:
                extra["signed_" + k] = j
        return extra, stats

    return rule


def report(replay, lock):
    ref = previous.read("2356-calibration", previous.REF)
    ctx = test.prepare(replay)
    rule = make_rule(ctx, ref, lock)
    p = test.evaluate(replay, ctx, "0.8B", test.LOCKS[0], rule, "signed_internal")
    p["checks"]["different"] = p["gains"]["relationOff"]["changed"] >= 0.01
    p["pass"] = all(p["checks"].values())
    for k, b in ref["profiles"]["0.8B"]["brier"].items():
        assert abs(p["brier"][k] - b) < 1e-13
    return {
        "run": 2368,
        "input": train.SOURCE,
        "source": lock,
        "reference": previous.REF,
        "draws": len(ctx[-1]),
        "profiles": {"0.8B": p},
        "pass": p["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(test.trial.prior.replay(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
