"""R1142–43. Preserve published controls and compare bounded temporal updates."""

import argparse
import json

import numpy as np
import rtm_age_bound as test
import rtm_age_evidence as alarm
import torch

LOCK = "1cf7bbfc5cb78e1e2bff0cdb01621820aebd0b56971bdf787096d22d29820fb1"
b, digest, root = test.b, test.digest, test.root


def controls():
    base, key = test.direct.controls()
    assert key == test.trial.FROZEN
    signal = b.fresh.read(alarm.PATH)
    prior = json.loads((root / "rtm-autoresearch-1043-evidence.json").read_bytes())
    assert digest(signal) == prior["forecasts"] and signal == alarm.prepare()
    inputs = alarm.score.controls()
    for k, x in base.items():
        for name, v in signal["outputs"][k]["choices"].items():
            assert name not in x
            x[name] = np.where(v, x["age_both"], x["low_learned"])
        p, y, _ = inputs[k]
        assert {n: float(((a - y) ** 2).mean()) for n, a in (p | x).items()} == prior[
            k
        ]["brier"]
    return base, inputs


def score(inputs, base, model, lock):
    doc = b.fresh.read(test.archive(model))
    assert digest(doc) == lock and doc == test.prepare(model)
    if model:
        _, ref = test.load_model(model)
        primary = model + "_bounded"
        original = model + "_original"
    else:
        primary = "time_bilinear_bounded"
        original = "time_bilinear"
    for k, x in base.items():
        extra = {n: np.array(p[k]) for n, p in doc["outputs"].items()}
        assert not x.keys() & extra.keys()
        x.update(extra)
        if model:
            assert (
                abs(
                    float(((x[original] - inputs[k][1]) ** 2).mean())
                    - ref[k]["brier"][model]
                )
                < 1e-12
            )
    result = alarm.score.evaluate(inputs, base, primary, "age_both")
    y = inputs["mixed"][1]
    shifts = {
        k: (
            ((base["mixed"][k] - y) ** 2 - (base["mixed"][primary] - y) ** 2).mean(
                (0, 2, 3)
            )
        ).tolist()
        for k in (original, "age_both")
    }
    return result | {
        "primary": primary,
        "original": original,
        "forecasts": lock,
        "changeStableGains": shifts,
        "costs": doc["costs"][primary],
    }


def report(model=None, lock=None):
    assert bool(model) == bool(lock)
    base, inputs = controls()
    direct = score(inputs, base, None, LOCK)
    results = {"heldTargets": 12288, "newTargets": 0, "direct": direct}
    if model:
        results[model] = score(inputs, base, model, lock)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.MODELS)
    parser.add_argument("--digest")
    args = parser.parse_args()
    torch.set_num_threads(1)
    b.decoder.print_report(report(args.model, args.digest))
