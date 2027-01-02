"""R1779. Paired order sensitivity of the independently frozen trust test."""

import json
import sys

import numpy as np
import rtm_trust_panel_trial as trial
import torch

seal, schedule = trial.seal, trial.seal.forecast
KINDS = ("off", *seal.MODELS)
PRIMARY = seal.root / "rtm-autoresearch-1275-trial.json"


def summarize(always, adaptive, kind):
    assert kind in ("block", "random")
    assert always.shape == adaptive.shape == (16,)

    def passes(a, g):
        return ((a > 0) if kind == "block" else (a < 0)) & (g >= 0.5 * a)

    margin = adaptive - always / 2
    subset = passes((always.sum() - always) / 15, (adaptive.sum() - adaptive) / 15)
    overall = bool(passes(always.mean(), adaptive.mean()))
    return {
        "A": always.tolist(),
        "G": adaptive.tolist(),
        "margin": margin.tolist(),
        "passedSeeds": int(passes(always, adaptive).sum()),
        "overall": overall,
        "leaveOneOut": subset.tolist(),
        "stable": bool((subset == overall).all()),
        "minMedianMax": np.quantile(margin, [0, 0.5, 1]).tolist(),
    }


def sequence(q, kind, steps, prior, stats):
    assert steps.shape == (32, 256)
    carry = np.stack([schedule.carry.weights(q, o, 1 / 16) for o in steps])
    adapt = np.stack([schedule.relevance.calculate(q, o, "learn")[0] for o in steps])
    for v, tag in ((carry, kind + "_all"), (adapt, kind + "_learn")):
        r = stats[tag]
        w = v.reshape(32, 8, 32, 64)
        for expected, observed in (
            (r["avg"], w.mean(0)),
            (r["second"], (w * w).mean(0)),
        ):
            np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-10)
    if kind == "block":
        np.testing.assert_allclose(
            carry.mean(0).reshape(8, 32, 64),
            prior["partial"]["weights"],
            atol=1e-10,
            rtol=0,
        )
    return carry.reshape(32, 8, 32, 64), adapt.reshape(32, 8, 32, 64)


def pairs(raw, delta, y, mask, w):
    values = raw + w * delta
    loss = (values - y) ** 2
    assert mask.shape == (4, 32) and mask.sum() == 64
    return loss[:, mask].mean((1, 2)).reshape(16, 2).mean(1)


def report(lock):
    assert seal.sha(PRIMARY) == lock
    ref = json.loads(PRIMARY.read_bytes())
    items, (_, arrays), key = seal.load()
    assert ref["commitment"] == key and ref["targets"] == 16384
    raw, arms, prior, stats = arrays
    q = np.array(prior["rows"]["reset"]["weights"]).reshape(256, 64)
    ys = []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        assert seal.sha(path) == ref["outcomes"][str(v)]["sha256"]
        arc = seal.b.fresh.read(path)
        assert arc["publication"] == ref["outcomes"][str(v)]["publication"]
        ys.append(trial.decode(v, item, arc, key)[0])
    y = np.stack(ys)
    valid = np.array([e["matched"] for e in items], bool)
    assert y.shape == (8, 32, 64)
    results = {}
    for kind, steps in (("block", schedule.blocks()), ("random", schedule.shuffled())):
        a, g = sequence(q, kind, steps, prior["rows"], stats)
        out = {}
        for name, start in (("usual", 0), ("shifted", 4)):
            sl = slice(start, start + 4)
            base = ref["panels"][name]
            out[name] = {}
            gains = {}
            for k in KINDS:
                x = raw[k][sl]
                d = schedule.old.endpoints(arms, k)[sl] - x
                r = prior["rows"]["reset"]["outputs"][k]
                reset = trial.registered.prev.loss(np.array(r)[sl], y[sl])[
                    valid[sl]
                ].mean()
                full, adapt = [
                    reset - pairs(x, d, y[sl], valid[sl], w[:, sl]) for w in (a, g)
                ]
                if k == "off":
                    direct = base["direct"]
                    fixed = "partial_off" if kind == "block" else "random_all_off"
                    expected = trial.registered.grade(
                        direct[kind + "_learn_off"], direct[fixed], direct["reset_off"]
                    )
                else:
                    model = base["rows"][kind + "_learn"]["models"][k]
                    expected = model["half"]
                    assert (
                        abs(reset - model["brier"] - model["vs"]["reset_" + k]["gain"])
                        < 1e-11
                    )
                np.testing.assert_allclose(
                    [full.mean(), adapt.mean()],
                    [expected["keepGain"], expected["gain"]],
                    rtol=0,
                    atol=1e-10,
                )
                result = summarize(full, adapt, kind)
                if name == "shifted":
                    assert result["overall"] == ref["half"][kind][k]["pass"]
                gains[k] = adapt
                difference = adapt - gains["off"]
                out[name][k] = result | {
                    "effectOverOff": difference.tolist(),
                    "meanEffectOverOff": float(difference.mean()),
                }
        results[kind] = out
    return {
        "run": 1779,
        "source": lock,
        "commitment": key,
        "newTargets": 0,
        "orders": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
