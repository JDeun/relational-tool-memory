"""R1594. Apply retrospective evidence only to the current activity probability."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_conditional_score as source
import torch

b, root, timed = source.b, source.root, source.study.onset
review = timed.review
PATH = root / "rtm-autoresearch-1594-activity.json.gz"


def indicator(none, live):
    # Replace the tool output with the indicator of an active span at t.
    n = len(none)
    t = np.arange(n)
    idle = np.zeros_like(none)
    idle[:, 0] = none.sum(-1)
    data = np.zeros_like(live)
    data[..., 0] = live.sum(-1)
    data[t, :, :, t, 1] = data[t, :, :, t, 0]
    data[t, :, :, t, 0] = 0
    return idle, data


def mix(values, weight):
    return values[:, 1] + weight * (values[:, 4] - values[:, 1])


def evaluate(row, s, weights, hazards):
    none, paths, old = review.spans(row)
    idle, live, p = timed.adjust(none, paths, weights)
    values, _ = timed.policies(s, p, old)
    cells = indicator(idle, live)
    active = review.predict(*cells, values)
    zero = review.predict(*cells, np.zeros_like(values[:1, 0]))[0]
    both = review.predict(idle, live, values[:, 0])
    after = timed.timing.state.kernel(row, s, onset=hazards)[2]
    np.testing.assert_allclose(
        active[:, 3], after[:, :, 1:].sum((-1, -2)), atol=1e-12, rtol=0
    )
    assert np.all(active[..., zero == 0] == 0)
    return active, zero, both, cells, p


def prepare(folder):
    doc = b.fresh.read(source.study.PATH)
    before = b.fresh.read(timed.PATH)
    assert (
        timed.timing.digest(doc) == source.LOCK
        and timed.timing.digest(before)
        == "aa591d87b281304171355728a1b6546404b90b82ea6bde600a9039559e991a0a"
    )
    data, manifest, _, signals, _, hashes = review.trial.raw.inputs()
    mix_prior, base = timed.inputs()
    weights = timed.ratios(mix_prior)
    hazards = timed.timing.prior.hazards(np.broadcast_to(mix_prior, (len(signals), 9)))
    values = np.array(doc["predictions"]).reshape(12, 32, 64, 5)
    current = np.array(doc["mass"])[..., 1:].sum(-1).reshape(12, 32, 64)
    s = np.stack(list(signals.values())).reshape(len(signals), 12, 32, 64, 3)
    activity = np.empty((*s.shape[:-2], len(timed.NAMES), 64))
    outputs = np.empty_like(activity)
    errors = np.zeros(3)
    shifted = np.zeros(len(signals), int)
    original = np.stack(
        [before["models"][m]["predictions"]["review"] for m in signals]
    ).reshape(s.shape[:-1])
    start = perf_counter()
    for i, item in enumerate(data["sets"][4:]):
        v = item["version"]
        factors = timed.timing.state.factors.load(folder, v)
        assert (
            timed.timing.state.factors.digest(factors)
            == manifest["versions"][str(v)]["factors"]
        )
        for g, row in enumerate(zip(*factors, strict=True)):
            scores = s[:, i, g]
            act, zero, both, cells, p = evaluate(row, scores, weights, hazards)
            forecasts = mix(values[i, g], act)
            activity[:, i, g] = act
            outputs[:, i, g] = forecasts
            errors = np.maximum(
                errors,
                [
                    abs(zero - current[i, g]).max(),
                    abs(mix(values[i, g], zero) - values[i, g, :, 0]).max(),
                    abs(both - original[:, i, g]).max(),
                ],
            )
            undo = scores.copy()
            undo[:, 31] = 0
            withdrawn = review.predict(*cells, review.policy(p, undo)[0][:, 0])
            undo[:, 31] = scores[:, 31]
            restored = review.predict(*cells, review.policy(p, undo)[0][:, 0])
            np.testing.assert_allclose(restored, act[:, 0], rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                withdrawn[:, :31], act[:, 0, :31], rtol=0, atol=1e-12
            )
            shifted += (
                abs(forecasts[:, 0] - mix(values[i, g], withdrawn)) > 1e-12
            ).sum(-1)
        print(v, perf_counter() - start, flush=True)
    assert errors.max() < 1e-12 and shifted.min() > 0
    assert (
        0 <= activity.min() <= activity.max() <= 1
        and 0 <= outputs.min() <= outputs.max() <= 1
    )
    models = {}
    for j, m in enumerate(signals):
        models[m] = {
            "affected": int(shifted[j]),
            "predictions": {
                name: outputs[j, :, :, h].reshape(base.shape).tolist()
                for h, name in enumerate(timed.NAMES)
            },
            "activity": {
                name: activity[j, :, :, h].reshape(base.shape).tolist()
                for h, name in enumerate(timed.NAMES)
            },
        }
    return {
        "run": 1594,
        "source": source.LOCK,
        "proofs": hashes,
        "errors": errors.tolist(),
        "models": models,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare(parser.parse_args().folder)
    b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(
        timed.timing.digest(doc),
        doc["errors"],
        {k: v["affected"] for k, v in doc["models"].items()},
    )
