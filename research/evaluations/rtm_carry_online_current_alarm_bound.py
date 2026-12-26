"""R2309–2311. Hindsight bounds for one review per path under alarm restrictions."""

import itertools
import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_alarm_fallback as test
import torch

old, trial, dev, W = test.old, test.trial, test.dev, test.W
PATH = old.study.INPUT.with_name("rtm-autoresearch-2308-fallback.json")
LOCK = "a37dcabe8bd5cb936f8fd0632bcec5b266b3d716dd694820dd4a639e6a0ed9d9"


def space(z, direct):
    a, off, _, b = z

    def union(*votes):
        v = np.stack(votes)
        return (v >= 0).any(0), (v < 0).any(0)

    free = np.ones_like(a, bool)
    return {
        "pair": union(a, b),
        "three": union(a, b, off),
        "four": union(a, b, off, direct),
        "offset": (off + 2 >= 0, off - 2 < 0),
        "free": (free, free),
    }


def attainable(fire, wait):
    assert fire.shape == wait.shape and fire.shape[-1] == 3 and (fire | wait).all()
    survive = np.concatenate(
        [np.ones_like(wait[..., :1]), wait.cumprod(-1, dtype=bool)], axis=-1
    )
    ok = survive.copy()
    ok[..., :3] &= fire
    enum = np.zeros_like(ok)
    for sequence in itertools.product([False, True], repeat=3):
        first = (*sequence, True).index(True)
        enum[..., first] |= np.where(sequence, fire, wait).all(-1)
    np.testing.assert_array_equal(ok, enum)
    assert ok.any(-1).all()
    return ok


def best(cost, fire, wait, ok):
    # Minimize total loss within a whole path, never per individual request.
    out = np.where(ok, cost, np.inf).min(-1)
    value = cost[..., 3]
    for t in (2, 1, 0):
        value = np.minimum(
            np.where(fire[..., t], cost[..., t], np.inf),
            np.where(wait[..., t], value, np.inf),
        )
    np.testing.assert_array_equal(value, out)
    return out


def controls(ctx, z):
    _, _, _, _, choices, raw, other, _, _ = ctx
    j = dict(zip(test.NAMES, old.decisions(z), strict=True))
    j.update(test.screens(z, raw["direct"])[0])
    for k in ("direct", "mlp", "ordinal"):
        j[k] = choices[k]
    p = {k: np.eye(4)[v] for k, v in j.items()}
    p["matchedDirect"] = other
    return p


def summarize(sums, m, draws):
    counts = m.sum(-1).ravel()
    numerators = np.stack(list(sums.values()), axis=-1)
    assert numerators.shape == (384, len(sums))
    totals = draws @ counts
    assert (totals > 0).all()
    samples = (draws @ numerators) / totals[:, None]
    bounds = np.quantile(samples, [0.025, 0.975], axis=0)
    means = numerators.sum(0) / counts.sum()
    panel = (
        numerators.reshape(3, 128, -1).sum(1) / counts.reshape(3, 128).sum(-1)[:, None]
    )
    return {
        k: {
            "mean": float(means[i]),
            "bounds": bounds[:, i].tolist(),
            "panelMeans": panel[:, i].tolist(),
        }
        for i, k in enumerate(sums)
    }


def costs(replay):
    y = trial.review.previous.score.prior.prev.source.direct.load()[3].reshape(
        384, 1, 64
    )
    loss = (replay[1][1:5] - y) ** 2
    base = (replay[0] - y) ** 2
    _, masks = trial.review.previous.risks(replay[0][None])
    return loss, base, masks


def profile(ctx, key, lock, raw, ref):
    loss, base, masks = raw
    z, _ = old.verified(test.PATHS[key], key, lock, ctx[0])
    p = controls(ctx, z)
    opts = space(z, ctx[5]["direct"])
    possible = {k: attainable(*v) for k, v in opts.items()}
    prior = None
    rows = {}
    for k, ok in possible.items():
        if prior is not None:
            assert not (prior & ~ok).any()
        prior = ok
        assert not ((p["internal"] + p["mixed"] > 0) & ~ok).any()
        rows[k] = {
            "flexible": float(((ok.sum(-1) > 1) @ W).mean()),
            "histories": int((ok.sum(-1) > 1).any(-1).sum()),
            "protect": {},
        }
    for phase in dict.fromkeys((*dev.PHASES, *dev.PROTECTED)):
        m = masks[phase]
        mask = m.reshape(384, 1, 64)
        c = np.moveaxis((loss * mask).sum(-1), 0, -1)
        absent = (base * mask).sum(-1)
        control = {k: (c * v).sum(-1) for k, v in p.items()}
        if phase == "all":
            for k, v in control.items():
                assert abs(float((v @ W).sum() / m.sum()) - ref["brier"][k]) < 1e-13
            assert (
                abs(float((absent @ W).sum() / m.sum()) - ref["brier"]["none"]) < 1e-13
            )
        sums = {}
        for name, ok in possible.items():
            low = best(c, *opts[name], ok)
            if phase in dev.PHASES:
                for k, v in control.items():
                    sums[name, k] = (v - low) @ W
            if phase in dev.PROTECTED:
                sums[name, "none"] = (absent - low) @ W
        summary = summarize(sums, m, ctx[-1])
        for (name, k), v in summary.items():
            if k == "none":
                rows[name]["protect"][phase] = v
            else:
                rows[name].setdefault(phase, {})[k] = v
        for name in possible:
            k = "internal" if phase in dev.PHASES else "none"
            # The original estimator aggregates per history before resampling.
            history = sums[name, k].reshape(3, 128)
            valid = m.any(-1)
            ix = m.argmax(-1)
            synthetic = np.zeros_like(m, dtype=float)
            np.put_along_axis(synthetic, ix[..., None], history[..., None], axis=-1)
            assert not history[~valid].any()
            ref_stats = trial.compare(synthetic, m, ctx[-1])
            np.testing.assert_allclose(
                ref_stats["bounds"], summary[name, k]["bounds"], atol=1e-13, rtol=0
            )
    for r in rows.values():
        r["excludedBy"] = [
            f"{phase}/{k}"
            for phase in dev.PHASES
            for k, v in r[phase].items()
            if v["bounds"][0] <= 0
        ]
        r["excludedBy"] += [
            f"protect/{k}" for k, v in r["protect"].items() if min(v["panelMeans"]) < 0
        ]
    return rows


def report(replay):
    assert old.model.sha(PATH) == LOCK
    ref = json.loads(PATH.read_text())
    ctx = test.prepare(replay)
    raw = costs(replay)
    return {
        "run": 2311,
        "source": LOCK,
        "draws": len(ctx[-1]),
        "profiles": {
            k: profile(ctx, k, lock, raw, ref["profiles"][k])
            for k, lock in zip(test.PATHS, test.LOCKS, strict=True)
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(trial.prior.replay())
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
