"""R1609. Commit one write per step before updating the shared memory."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_decay_score as earlier
import torch

study, b, internal = earlier.study, earlier.b, earlier.internal
timing, review, timed = study.timing, study.review, study.timed
PATH = internal.root / "rtm-autoresearch-1609-select.json.gz"
NAMES = ("selected", "zero", "linear", "reverse", "late", "always", "direct")


def choose(active, signals):
    assert (
        active.ndim == 1
        and active[0] == 0
        and 0 <= active.min() <= active.max() <= 1 + 1e-12
    )
    high = active >= 0.5
    delay = np.r_[False, high[:-1]]
    low = signals["bilinear"]
    mask = high[:, None]
    rows = []
    for m in internal.MODELS:
        s = signals[m]
        rows.extend(
            (
                np.where(mask, s, low),
                np.where(mask, 0.0, low),
                np.where(mask, signals["linear"], low),
                np.where(mask, low, s),
                np.where(delay[:, None], s, low),
                s,
                low,
            )
        )
    return np.stack(rows), high, delay


def prepare(folder):
    old = b.fresh.read(study.PATH)
    assert timing.digest(old) == earlier.LOCK
    source = b.fresh.read(study.activity.source.study.PATH)
    assert timing.digest(source) == study.activity.source.LOCK
    _, _, _, signals, _, hashes = review.trial.raw.inputs()
    assert hashes == old["proofs"]
    mix, base = timed.inputs()
    ratio = timed.ratios(mix)
    data, _ = timing.read()
    probs = (
        np.asarray([r["x"] for r in data["sets"][4:]])
        .reshape(384, 64, 3, 2)[:, :, 1:]
        .sum((-1, -2))
    )
    np.testing.assert_allclose(
        probs,
        np.array(source["mass"])[..., 1:].sum(-1).reshape(384, 64),
        rtol=0,
        atol=1e-12,
    )
    values = np.array(source["predictions"]).reshape(384, 64, 5)
    streams = {m: np.asarray(s).reshape(384, 64, 3) for m, s in signals.items()}
    outputs = np.empty((384, len(internal.MODELS), len(NAMES), 64))
    counts = np.zeros((384, 2), int)
    shifted = np.zeros(3, int)
    selected = np.empty_like(probs, dtype=bool)
    for g, row in enumerate(timed.timing.prior.records(folder, 4, 16)):
        none, paths, _ = review.spans(row)
        idle, live, _ = timed.adjust(none, paths, ratio)
        cells = study.activity.indicator(idle, live)
        weights = study.retention(np.asarray(old["distance"][g]), old["mean"])[:1]
        s, high, delay = choose(probs[g], {m: z[g] for m, z in streams.items()})
        selected[g] = high
        counts[g] = [high.sum(), delay.sum()]
        pred = study.predict(cells, s, weights)[:, 0].reshape(3, len(NAMES), 64)
        outputs[g] = study.activity.mix(values[g], pred)
        chosen = s[:: len(NAMES)]
        undo = chosen.copy()
        undo[:, 31] = 0
        revoked = study.predict(cells, undo, weights)[:, 0]
        undo[:, 31] = chosen[:, 31]
        restored = study.predict(cells, undo, weights)[:, 0]
        np.testing.assert_allclose(restored, pred[:, 0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(revoked[:, :31], pred[:, 0, :31], rtol=0, atol=1e-12)
        shifted += (
            abs(outputs[g, :, 0] - study.activity.mix(values[g], revoked)) > 1e-12
        ).sum(-1)
    assert g == 383 and shifted.min() > 0 and 0 <= outputs.min() <= outputs.max() <= 1
    models = {}
    for j, m in enumerate(internal.MODELS):
        preds = {k: outputs[:, j, h].reshape(base.shape) for h, k in enumerate(NAMES)}
        for k, ref in (("always", m), ("direct", "bilinear")):
            np.testing.assert_allclose(
                preds[k], old["models"][ref]["outputs"]["observed"], rtol=0, atol=1e-12
            )
        for k in ("zero", "linear", "direct"):
            np.testing.assert_allclose(
                preds[k],
                outputs[:, 0, NAMES.index(k)].reshape(base.shape),
                rtol=0,
                atol=1e-12,
            )
        models[m] = {
            "changed": int(shifted[j]),
            "outputs": {k: z.tolist() for k, z in preds.items()},
        }
    return {
        "run": 1609,
        "parent": earlier.LOCK,
        "models": models,
        "selected": selected.reshape(base.shape).tolist(),
        "counts": counts.tolist(),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    result = prepare(parser.parse_args().folder)
    if not PATH.exists():
        b.fresh.write(PATH, result)
    assert b.fresh.read(PATH) == result
    print(
        timing.digest(result),
        np.array(result["counts"]).sum(0),
        {m: v["changed"] for m, v in result["models"].items()},
    )
