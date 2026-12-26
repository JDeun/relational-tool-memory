"""R1148. Score sequential forecasts conditionally on 32 fixed orderings."""

import argparse
import json

import numpy as np
import rtm_age_stream as study
import torch

test = study.test
DIRECT = "a004f5b51a0c9474261065c3c1489613ca42b529839bd2e64811badb0eca1c48"


def verified(model, lock):
    doc = test.b.fresh.read(study.archive(model))
    assert test.digest(doc) == lock and doc == study.prepare(model)
    return doc


def rows(delta):
    return {
        "mean": float(delta.mean()),
        "min": float(delta.min()),
        "max": float(delta.max()),
        "positive": int((delta > 0).sum()),
        "blockedFirst": float(delta[::2].mean()),
        "mixedFirst": float(delta[1::2].mean()),
        "values": delta.tolist(),
    }


def panel(loss, model, ref):
    base = ref["direct"]
    best = min(base, key=base.get)
    primary = model + "_forget"
    key = model + "_fixed"
    for n in ("off", "time_linear", "time_bilinear", "time_reverse", model):
        k = model + "_original" if n == model else "age_both" if n == "off" else n
        np.testing.assert_allclose(
            loss[n + "_fixed"].mean(1), ref["model"][k], rtol=0, atol=1e-12
        )
    raw = {k: v.mean(1) for k, v in loss.items()}
    delta = {k: rows(v - raw[primary]) for k, v in raw.items() if k != primary}
    controls = {k: v["mean"] for k, v in delta.items() if not k.startswith(model)}
    same = {k: v["mean"] for k, v in delta.items() if k.startswith(model)}
    margin = float(base[best] - raw[primary].mean())
    passed = (
        min(margin, min(controls.values()), min(same.values())) >= 0.0005
        and delta["off_forget"]["min"] > 0
    )
    return {
        "pass": bool(passed),
        "prior": best,
        "priorGain": margin,
        "primary": primary,
        "strongestNewDirect": min(controls, key=controls.get),
        "brier": {k: float(v.mean()) for k, v in raw.items()},
        "vs": delta,
        "familyGains": {
            k: (loss[k] - loss[primary]).mean(0).tolist()
            for k in ("off_forget", key, min(controls, key=controls.get))
        },
    }


def report(model, lock):
    control = verified(None, DIRECT)
    internal = verified(model, lock)
    assert (
        internal["plans"] == control["plans"]
        and internal["evidence"] == control["evidence"]
    )
    params = study.source(None)[3] | study.source(model)[3]
    ref = json.loads((test.root / f"rtm-autoresearch-1145-{model}.json").read_bytes())
    inp = test.data.score.controls()
    _, visibility = test.data.score.pairs.cal.reuse.paired.gap.visibility(
        inp["pairs"][2]
    )
    losses = {layout: {"pairs": {}, "mixed": {}} for layout in study.LAYOUTS}
    for a, m, k, p in study.forecasts(params, control["plans"]):
        doc = internal if k == model else control
        assert study.sha(p) == doc["hashes"][f"{a}/{m}/{k}"]
        for group, raw in (("pairs", p[:, :8192]), ("mixed", p[:, 8192:])):
            y = inp[group][1]
            pred = raw.reshape(32, *y.shape)
            if group == "pairs":
                np.testing.assert_allclose(
                    pred[..., 0, :][:, ~visibility],
                    pred[..., 1, :][:, ~visibility],
                    rtol=0,
                    atol=1e-12,
                )
                axes = (1, 3, 4, 5)
            else:
                axes = (2, 3, 4)
            v = ((pred - y) ** 2).mean(axes)
            assert v.shape == (32, 4)
            losses[a][group][k + "_" + m] = v
    results = {}
    for a, data in losses.items():
        results[a] = {}
        for k, loss in data.items():
            scores = {
                name: ref[t][k]["brier"]
                for name, t in (("model", model), ("direct", "direct"))
            }
            results[a][k] = panel(loss, model, scores)
            ids = slice(0, 64) if k == "pairs" else slice(64, None)
            results[a][k]["meanRate"] = {
                m: float(
                    np.mean(
                        [p["layouts"][a]["rates"][m][ids] for p in control["plans"]]
                    )
                )
                for m in study.METHODS
            }
    return {
        "run": 1148,
        "model": model,
        "direct": DIRECT,
        "plans": lock,
        "reference": test.digest(ref),
        "newTargets": 0,
        "heldTargets": 12288,
        "pass": all(v["pass"] for v in results["blocked"].values()),
        "layouts": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS, required=True)
    parser.add_argument("--digest", required=True)
    args = parser.parse_args()
    test.b.decoder.print_report(report(args.model, args.digest))
