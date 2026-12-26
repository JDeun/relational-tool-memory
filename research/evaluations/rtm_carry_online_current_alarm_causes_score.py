"""R2336–2338. Matched controls for four posterior-weighted state interactions."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_alarm_causes as fit
import torch

test, model = fit.test, fit.model
old = test.old


def weighted(x, values):
    p = np.stack([x[..., 0, 6], x[..., 1, 2], x[..., 1, 3], x[..., 1, 1]], axis=-1)
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1 + 1e-12).all()
    np.testing.assert_allclose(p.sum(-1), 1, rtol=0, atol=1e-12)
    return (p * values).sum(-1)


def validate(lock, x, offset, *, path=fit.PATH, projection=weighted):
    assert model.sha(path) == lock
    with (
        np.load(path) as f,
        np.load(old.study.WEIGHTS) as orig,
        np.load(test.PATHS["0.8B"]) as base,
    ):
        assert (
            str(f["source"]) == fit.data.SOURCE and str(f["input"]) == old.study.SOURCE
        )
        assert tuple(f["words"]) == fit.WORDS and tuple(f["names"]) == fit.READ
        assert f["checks"].shape == (2, 6) and abs(f["checks"]).max() < 1e-8
        assert f["massErrors"].shape == (2,) and abs(f["massErrors"]).max() < 1e-12
        np.testing.assert_array_equal(f["order"], orig["schedule"])
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        np.testing.assert_array_equal(f["h"], base["mixed"])
        assert float(f["cut"]) == float(orig["cut"]) and float(f["scale"]) == float(
            orig["scale"]
        )
        for k in fit.FIT:
            assert f[k].shape == (2, 8, 8) and np.isfinite(f[k]).all()
            assert f[k + "_loss"].shape == (256,) and np.isfinite(f[k + "_loss"]).all()
        v, s = f["tokens"], f["scores"]
        assert v.shape == (len(fit.READ), 384, 9, 3, 4) and s.shape == v.shape[:-1]
        assert np.isfinite(v).all() and np.isfinite(s).all()
        np.testing.assert_allclose(v.mean(-1), 0, rtol=0, atol=1e-10)
        np.testing.assert_allclose(projection(x, v), s, rtol=0, atol=1e-12)
        data = dict(zip(fit.READ, v, strict=True))
        assert not data["relationOff"].any()
        np.testing.assert_allclose(
            data["postRotate"],
            np.roll(data["internal"], 1, axis=-1),
            rtol=0,
            atol=1e-10,
        )
        a, b = x[..., 0, :], x[..., 1, :]
        z = (a @ f["direct"][0]) * (b @ f["direct"][1])
        raw = z[..., ::2] - z[..., 1::2]
        direct = raw - raw.mean(-1, keepdims=True)
        np.testing.assert_allclose(data["direct"], direct, rtol=0, atol=1e-10)
        for k in ("mixed", "linearized"):
            w = f["mixed" if k == "mixed" else "internal"]
            matrix = w[0] @ f["h"] @ w[1].T / float(f["scale"])
            np.testing.assert_allclose(matrix, f[k + "_matrix"], rtol=0, atol=1e-12)
            raw = np.einsum("...i,kij,...j->...k", a, matrix, b)
            np.testing.assert_allclose(data[k], raw, rtol=0, atol=1e-10)
            np.testing.assert_array_equal(
                offset + 2 * np.tanh(projection(x, raw)) >= 0,
                offset + 2 * np.tanh(s[fit.READ.index(k)]) >= 0,
            )
        return dict(zip(fit.READ, s, strict=True))


def report(replay, lock):
    ctx = test.prepare(replay)
    data = validate(lock, ctx[0], ctx[5]["relationOff"])

    def rule(z, direct):
        extra, _ = test.screens(z, direct)
        for k, s in data.items():
            j = old.decisions(z[1] + 2 * np.tanh(s))
            if k == "relationOff":
                np.testing.assert_array_equal(j, ctx[4][k])
            else:
                extra["causes_" + k] = j
        return extra, {}

    profile = test.evaluate(replay, ctx, "0.8B", test.LOCKS[0], rule, "causes_internal")
    profile["checks"]["different"] = profile["gains"]["relationOff"]["changed"] >= 0.01
    profile["pass"] = all(profile["checks"].values())
    return {
        "run": 2338,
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
