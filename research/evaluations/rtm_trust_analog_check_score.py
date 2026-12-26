"""R1828. Location accuracy and paired tool error after one past-record check."""

import json
import sys

import numpy as np
import rtm_trust_analog_policy as policy
import rtm_trust_analog_score as grade
import torch

trial, mem = policy.trial, policy.mem
PRIMARY = "internal_weighted"


def costs(s, pair, y, e):
    m, u, _, cap = mem.proj.components(*pair, e)
    h = policy.strengths(s[:8], cap).reshape(8, *m.shape)
    p = m + h[:, None] * u
    assert p.min() >= -1e-10 and p.max() <= 1 + 1e-10
    loss = (1 - e) * (p[:, 0] - y) ** 2 + e * (p[:, 1] - y) ** 2
    return loss[0].ravel(), loss[1:].reshape(7, -1)


def outcomes(clean, dirty, choice):
    n = len(clean)
    assert dirty.shape == choice.shape == (7, n) and n % 7 == 0

    def pool(x):
        return x.reshape(7, -1, 7).mean((0, 2))

    hit = choice == np.arange(7)[:, None]
    return pool(np.where(hit, clean, dirty)), pool(hit)


def strategies(s, actions, pair, y, e, q):
    values = {"weight": (grade.source.loss(q, y, e), None)}
    for k, v, options in zip(trial.ARMS, s, actions, strict=True):
        clean, dirty = costs(v, pair, y, e)
        for rule, pick in zip(policy.RULES, options, strict=True):
            values[k + "_" + rule] = outcomes(clean, dirty, pick)
        missed = dirty.reshape(7, -1, 7).mean((0, 2))
        restored = clean.reshape(-1, 7).mean(1)
        values[k + "_none"] = (missed, np.zeros_like(restored))
        values[k + "_random"] = (
            (6 * missed + restored) / 7,
            np.full_like(restored, 1 / 7),
        )
        values[k + "_perfect"] = (restored, np.ones_like(restored))
    return values


def panel(rows, mask, counts):
    assert mask.shape == (256,) and mask.sum() == 64
    base, hit = rows[PRIMARY]
    result = {}
    for name, (v, h) in rows.items():
        r = grade.source.grade.compare((v - base)[mask], counts)
        r["brier"] = float(v[mask].mean())
        if h is not None:
            r["hit"] = float(h[mask].mean())
            delta = grade.source.grade.compare((hit - h)[mask], counts)
            r["hitGain"] = delta["gain"]
            r["hitBounds"] = delta["bounds"]
        result[name] = r
    return result


def load(raw, lock):
    sha = mem.data.seal.sha
    assert sha(policy.PATH) == lock and sha(trial.PATH) == raw
    with np.load(policy.PATH, allow_pickle=False) as f:
        current = policy.prepare(raw)
        assert set(f.files) == set(current)
        for k, v in current.items():
            np.testing.assert_array_equal(v, f[k])
    return current


def evaluate(raw, lock):
    chosen = load(raw, lock)
    rows, _ = mem.inputs()
    counts = grade.source.grade.score.draws()
    panels = {}
    with (
        np.load(trial.PATH, allow_pickle=False) as f,
        np.load(trial.prior.PATH, allow_pickle=False) as orig,
    ):
        for key, prev, _, y, valid, _ in grade.prior.pools():
            assert (valid.reshape(2, 4, 2, 16).sum(-1) == 8).all()
            for ix, e in enumerate(grade.RATES):
                q = prev[ix, grade.prior.score.NAMES.index("base_weight")]
                values = strategies(f[key], chosen[key][ix], rows[key], y, e, q)
                for k in trial.ARMS:
                    p = orig[key][ix, trial.exp.NAMES.index(k)]
                    np.testing.assert_allclose(
                        values[k + "_perfect"][0],
                        grade.source.loss(p, y, e),
                        rtol=0,
                        atol=1e-10,
                    )
                    np.testing.assert_allclose(
                        values[k + "_nearest"][1], 1 / 7, rtol=0, atol=1e-12
                    )
                for i, phase in enumerate(("usual", "shifted")):
                    active = np.arange(256) // 128 == i
                    a = panel(values, active & valid, counts)
                    b = panel(values, active & ~valid, counts)
                    ok = (
                        all(
                            v["better"]
                            for k, v in a.items()
                            if k != PRIMARY and not k.endswith("_perfect")
                        )
                        and b["weight"]["gain"] >= 0
                    )
                    panels.setdefault(key + "_" + phase, {})[str(e)] = {
                        "matched": a,
                        "mismatch": b,
                        "passesSubset": ok,
                    }
    return {
        "run": 1828,
        "raw": raw,
        "lock": lock,
        "development": True,
        "newTargets": 0,
        "primary": PRIMARY,
        "panels": panels,
        "hitAboveChanceAtTen": sum(
            p["0.1"]["matched"][PRIMARY]["hit"] > 1 / 7 for p in panels.values()
        ),
        "positiveAtTen": {
            k: sum(v["0.1"]["matched"][k]["gain"] > 0 for v in panels.values())
            for k in values
            if k != PRIMARY
        },
        "passesSubset": all(
            v["passesSubset"] for p in panels.values() for v in p.values()
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(
        json.dumps(evaluate(*sys.argv[1:]), sort_keys=True, indent=2, allow_nan=False)
    )
