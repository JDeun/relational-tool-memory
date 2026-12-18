"""R2323–2324. Apply one training-only waiting schedule across all four backbones."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_alarm_wait as fit
import torch

test = fit.test
old = test.old
LOCK = "f6e99c053f1927c72e9a9df55b01b1b35543fc0f40228af53a771ca13858387e"


def policy(shift, mlp):
    def rule(z, direct):
        extra, _ = test.screens(z, direct)
        logits = np.stack([*z, direct, mlp])
        new = old.decisions(logits + shift)
        assert np.all(new >= old.decisions(logits))
        extra.update(
            zip(
                ("wait", "waitOff", "waitRotate", "waitMixed", "waitDirect", "waitMLP"),
                new,
                strict=True,
            )
        )
        delayed = old.decisions(z[0]) != new[0]
        assert not (delayed & (old.decisions(z[0]) != 0)).any()
        return extra, {
            "delayed": float((delayed @ test.W).mean()),
            "extraSlots": float(((new[0] - old.decisions(z[0])) @ test.W).mean()),
        }

    return rule


def report(replay):
    assert fit.model.sha(fit.PATH) == LOCK
    with np.load(fit.PATH) as f:
        for k, v in fit.train().items():
            np.testing.assert_array_equal(v, f[k])
        shift = f["shift"]
    np.testing.assert_array_equal(shift, [-0.75, 0, 0])
    ctx = test.prepare(replay)
    rule = policy(shift, ctx[5]["mlp"])
    profiles = {}
    for key, lock in zip(test.PATHS, test.LOCKS, strict=True):
        p = test.evaluate(replay, ctx, key, lock, rule, "wait")
        assert p["activity"]["delayed"] == p["gains"]["internal"]["changed"]
        p["checks"]["different"] = p["gains"]["waitOff"]["changed"] >= 0.01
        p["pass"] = all(p["checks"].values())
        profiles[key] = p
    return {
        "run": 2324,
        "source": LOCK,
        "shift": shift.tolist(),
        "draws": len(ctx[-1]),
        "profiles": profiles,
        "pass": all(v["pass"] for v in profiles.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(test.trial.prior.replay())
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
