"""R2327–2328. Compare a sharpened internal policy with both bilinear controls."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_alarm_sharp as fit
import torch

test = fit.test
old = fit.old


def validate(lock, ctx):
    assert fit.model.sha(fit.PATH) == lock
    x = ctx[0]
    with (
        np.load(fit.PATH) as f,
        np.load(old.study.WEIGHTS) as orig,
        np.load(test.PATHS["0.8B"]) as base,
    ):
        assert (
            str(f["source"]) == fit.data.SOURCE and str(f["input"]) == old.study.SOURCE
        )
        assert tuple(f["names"]) == fit.READ
        np.testing.assert_array_equal(f["order"], fit.model.order().numpy())
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        np.testing.assert_array_equal(f["h"], base["mixed"])
        np.testing.assert_allclose(f["gradient"], fit.check(), atol=1e-12, rtol=0)
        assert abs(f["gradient"]).max() < 1e-12 and abs(f["checks"]).max() < 1e-8
        assert float(f["cut"]) == float(orig["cut"]) and float(f["scale"]) == float(
            orig["scale"]
        )
        data = dict(zip(fit.READ, f["scores"], strict=True))
        assert (
            f["scores"].shape == (len(fit.READ), 384, 9, 3)
            and np.isfinite(f["scores"]).all()
        )
        assert not data["relationOff"].any()
        errors = {}
        for k in fit.FIT:
            losses = f[k + "_loss"]
            assert losses.shape == (256,) and np.isfinite(losses).all()
            if k != "mixed":
                errors[k] = float(abs(losses[:128] - orig[k + "_loss"][:128]).max())
                assert errors[k] < 1e-8
        for k in ["mixed", "linearized"]:
            w = f["internal" if k == "linearized" else k]
            matrix = w[0] @ f["h"][3] @ w[1].T / float(f["scale"])
            np.testing.assert_allclose(matrix, f[k + "_matrix"], rtol=0, atol=1e-12)
            raw = np.einsum("...i,ij,...j->...", x[..., 0, :], matrix, x[..., 1, :])
            np.testing.assert_allclose(data[k], raw, rtol=0, atol=1e-10)
            off = ctx[5]["relationOff"]
            np.testing.assert_array_equal(
                off + 2 * np.tanh(raw) >= 0, off + 2 * np.tanh(data[k]) >= 0
            )
        for k in ["mlp", "direct"]:
            ref = test.prev.matched.compute(
                torch.from_numpy(x), k, torch.from_numpy(f[k])
            )
            np.testing.assert_allclose(data[k], ref, rtol=0, atol=1e-10)
        return data, errors


def report(replay, lock):
    ctx = test.prepare(replay)
    data, errors = validate(lock, ctx)

    def rule(z, direct):
        extra, _ = test.screens(z, direct)
        for k, s in data.items():
            choice = old.decisions(z[1] + 2 * np.tanh(s))
            if k == "relationOff":
                np.testing.assert_array_equal(choice, ctx[4][k])
            else:
                extra["sharp_" + k] = choice
        return extra, {"firstPassError": errors}

    profile = test.evaluate(replay, ctx, "0.8B", test.LOCKS[0], rule, "sharp_internal")
    profile["checks"]["different"] = profile["gains"]["relationOff"]["changed"] >= 0.01
    profile["pass"] = all(profile["checks"].values())
    return {
        "run": 2328,
        "source": lock,
        "input": old.study.SOURCE,
        "draws": len(ctx[-1]),
        "profiles": {"0.8B": profile},
        "pass": profile["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(test.trial.prior.replay(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
