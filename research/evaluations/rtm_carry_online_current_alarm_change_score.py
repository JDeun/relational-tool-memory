"""R2317–2318. Causal difference writes against level, compact and direct alarms."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_alarm_change as change
import rtm_carry_online_current_alarm_fallback as test
import torch

old = test.old
LOCK = "7b3763abb965c78cbf7b617b7b5e9d4fb923ccc22694c7b0e7a34dd5d64a7cf8"
TAGS = ["2313-change-08", "2314-change-2b", "2315-change-olmo", "2316-change-gemma"]


def direct_scores(x, offset):
    assert old.model.sha(old.study.WEIGHTS) == old.study.LOCK
    result = {}
    with np.load(old.study.WEIGHTS) as w:
        for k in ("direct", "mlp"):
            s = test.prev.matched.compute(
                torch.from_numpy(x), k, torch.from_numpy(w[k])
            )
            assert s.shape == offset.shape and np.isfinite(s).all()
            result[k] = offset + 2 * np.tanh(s)
    return result


def verify(path, key, lock, x):
    assert old.model.sha(path) == lock
    with np.load(path) as f, np.load(test.PATHS[key]) as g:
        assert str(f["input"]) == LOCK
        for k in (
            "weights",
            "backbone",
            "names",
            "ordinary",
            "mixed",
            "compact",
            "scale",
        ):
            np.testing.assert_array_equal(f[k], g[k])
        if key in change.port.MODELS:
            for k in ("positions", "revision", "ids", "heads"):
                np.testing.assert_array_equal(f[k], g[k])
            assert f["off_error"] < 1e-8
        assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
        s = f["scores"]
        assert s.shape == (4, 384, 9, 3) and np.isfinite(s).all() and not s[1].any()
        err = float(abs(s[..., 0] - g["scores"][..., 0]).max())
        assert err < 1e-8
        fast = np.einsum("...i,ij,...j->...", x[..., 0, :], g["compact"], x[..., 1, :])
        np.testing.assert_allclose(s[3], fast, rtol=0, atol=1e-10)
        null = ~x[..., 1, :].any(-1)
        if null.any():
            assert abs(s[:, null]).max() < 1e-8
        return (
            s,
            fast,
            {
                "firstError": err,
                "checks": f["checks"].tolist(),
                "unchanged": int(null.sum()),
                "newLock": lock,
            },
        )


def disagreement(z, direct, changed):
    votes = np.stack([z[0], z[1], z[3], direct]) >= 0
    unanimous = (votes == votes[0]).all(0)
    first = old.decisions(changed)
    active = test.reach(first)
    counter = active & unanimous & ((changed >= 0) != votes[0])
    return {
        "reached": test.counts(active),
        "unanimous": test.counts(active & unanimous),
        "overrule": test.counts(counter),
        "fraction": float((counter.any(-1) @ test.W).mean()),
        "histories": int(counter.any((1, 2)).sum()),
    }


def make_rule(x, s, fast, diag):
    def rule(z, direct):
        offset = z[1]
        new = offset + 2 * np.tanh(s)
        np.testing.assert_array_equal(new[3] >= 0, offset + 2 * np.tanh(fast) >= 0)
        np.testing.assert_array_equal(new[..., 0] >= 0, z[..., 0] >= 0)
        np.testing.assert_array_equal(new[1], offset)
        pair = direct_scores(x, offset)
        np.testing.assert_allclose(
            pair["direct"][..., 0], direct[..., 0], atol=1e-10, rtol=0
        )
        extra, _ = test.screens(z, direct)
        for j, k in ((0, "change"), (2, "changeRotate"), (3, "changeMixed")):
            extra[k] = old.decisions(new[j])
        extra["changeDirect"] = old.decisions(pair["direct"])
        extra["changeMLP"] = old.decisions(pair["mlp"])
        stats = disagreement(z, direct, new[0])
        return extra, {**diag, **stats}

    return rule


def report(replay, locks):
    assert old.model.sha(change.PATH) == LOCK
    exported = change.export()
    with np.load(change.PATH) as f:
        for k, v in exported.items():
            np.testing.assert_array_equal(v, f[k])
    ctx = test.prepare(replay)
    x = exported["x"]
    offset = ctx[5]["relationOff"]
    for k, v in direct_scores(ctx[0], offset).items():
        np.testing.assert_allclose(v, ctx[5][k], atol=1e-10, rtol=0)
    profiles = {}
    for key, old_lock, tag, lock in zip(
        test.PATHS, test.LOCKS, TAGS, locks, strict=True
    ):
        path = change.PATH.with_name(f"rtm-autoresearch-{tag}.npz")
        rule = make_rule(x, *verify(path, key, lock, x))
        profiles[key] = test.evaluate(replay, ctx, key, old_lock, rule, "change")
    return {
        "run": 2318,
        "input": LOCK,
        "weights": old.study.LOCK,
        "direct": old.prior.LOCK,
        "draws": len(ctx[-1]),
        "profiles": profiles,
        "pass": all(p["pass"] for p in profiles.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(test.trial.prior.replay(), sys.argv[1:])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
