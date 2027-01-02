"""R1144–45. Evaluate frozen corrections with the lower event prevalence."""

import argparse
import json

import numpy as np
import rtm_age_bound_score as old
import rtm_age_transport as test
import torch

LOCK = "b86780ed62e6d2d63993c5e5b16f66239acfd5a6f71401fcaf301e9389ac9010"


def add(base, doc):
    for k, x in base.items():
        assert not x.keys() & doc["outputs"].keys()
        x.update({n: np.array(p[k]) for n, p in doc["outputs"].items()})


def extend(base, inputs, model, lock):
    ref = json.loads(
        (test.root / f"rtm-autoresearch-1143-{model or 'olmo-1b'}.json").read_bytes()
    )[model or "direct"]
    prior = test.b.fresh.read(test.prior.archive(model))
    assert test.digest(prior) == ref["forecasts"] and prior == test.prior.prepare(model)
    add(base, prior)
    for k, x in base.items():
        p, y, _ = inputs[k]
        assert all(
            float(((v - y) ** 2).mean()) == ref[k]["brier"][n]
            for n, v in (p | x).items()
            if n in ref[k]["brier"]
        )
        assert set(ref[k]["brier"]) <= (p | x).keys()
    doc = test.b.fresh.read(test.archive(model))
    assert test.digest(doc) == lock and doc == test.prepare(model)
    add(base, doc)
    return doc


def row(base, inputs, model, lock):
    doc = extend(base, inputs, model, lock)
    key = (model or "time_bilinear") + "_transfer"
    original = model + "_original" if model else "time_bilinear"
    result = old.alarm.score.evaluate(inputs, base, key, "low_learned")
    y = inputs["mixed"][1]
    gains = {
        k: (
            ((base["mixed"][k] - y) ** 2 - (base["mixed"][key] - y) ** 2).mean(
                (0, 2, 3)
            )
        ).tolist()
        for k in (original, "age_both", "low_learned")
    }
    return result | {
        "primary": key,
        "original": original,
        "forecasts": lock,
        "changeStableGains": gains,
        "validation": {k: v for k, v in doc.items() if k != "outputs"},
    }


def report(model, lock):
    base, inputs = old.controls()
    direct = row(base, inputs, None, LOCK)
    internal = row(base, inputs, model, lock)
    return {"heldTargets": 12288, "newTargets": 0, "direct": direct, model: internal}


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS, required=True)
    parser.add_argument("--digest", required=True)
    args = parser.parse_args()
    test.b.decoder.print_report(report(args.model, args.digest))
