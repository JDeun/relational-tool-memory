"""R2355–2356. Score locked train-only mixtures against old and retuned readers."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_alarm_calibration as cal
import torch

fit, bound, test = cal.fit, cal.bound, cal.test
score = bound.score


def verify(lock):
    assert fit.model.sha(cal.PATH) == lock
    saved = cal.train()
    with np.load(cal.PATH) as f:
        assert set(f.files) == set(saved)
        for k, a in saved.items():
            np.testing.assert_array_equal(a, f[k])
        return dict(zip(cal.frozen.NAMES, f["coeff"], strict=True))


def make_rule(ctx, coeff):
    first = score.make_rule(ctx, bound.LOCK, bound.INPUT)
    _, held, _, _ = score.train.load(bound.INPUT)
    p = fit.masses(torch.from_numpy(ctx[0])).numpy()
    with np.load(score.train.PATH) as f:
        assert tuple(f["names"]) == fit.READ
        data = dict(zip(fit.READ, f["tokens"], strict=True))

    def rule(z, direct):
        extra, stats = first(z, direct)

        def apply(k, c):
            b = cal.basis(data[k], p, held.numpy())
            return test.old.decisions(
                z[1] + 2 * np.tanh(np.einsum("...k,k->...", b, c))
            )

        for k, c in coeff.items():
            extra["cal_" + k] = apply(k, c)
        extra["sameRotate"] = apply("postRotate", coeff["internal"])
        extra["sameMixed"] = apply("linearized", coeff["internal"])
        stats["coeff"] = {k: v.tolist() for k, v in coeff.items()}
        return extra, stats

    return rule


def report(replay, lock):
    coeff = verify(lock)
    ctx = test.prepare(replay)
    rule = make_rule(ctx, coeff)
    profile = test.evaluate(replay, ctx, "0.8B", test.LOCKS[0], rule, "cal_internal")
    profile["checks"]["different"] = profile["gains"]["relationOff"]["changed"] >= 0.01
    profile["pass"] = all(profile["checks"].values())
    ref = cal.PATH.with_name("rtm-autoresearch-2347-value.json")
    assert fit.model.sha(ref) == bound.REF
    original = json.loads(ref.read_text())["profiles"]["0.8B"]
    for k, b in original["brier"].items():
        assert abs(profile["brier"][k] - b) < 1e-13
    return {
        "run": 2356,
        "source": lock,
        "draws": len(ctx[-1]),
        "profiles": {"0.8B": profile},
        "pass": profile["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(test.trial.prior.replay(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
