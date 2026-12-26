"""R1613. Change only entry writes. Contrast retained and temporary substitution."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_split_score as prior
import torch

split, b = prior.study, prior.b
trial, decay, timed = split.study, split.decay, split.timed
PATH = trial.internal.root / "rtm-autoresearch-1613-entry.npz"
READERS = ("bilinear", "linear", *split.MODELS)
NAMES = (*READERS, *("-" + m for m in READERS), "zero")


def interventions(streams, enter, weights):
    assert streams.shape == (len(READERS), len(enter), 3)
    raw = np.concatenate((streams, -streams, np.zeros_like(streams[:1])))
    rows = np.where(enter[None, :, None], raw, streams[:1])
    delta = (rows[..., 1:] - rows[..., :1]).transpose(0, 2, 1)
    persistent = weights[:, None, :] * delta[:, None, :, :]
    temporary = (
        persistent[:1]
        + np.eye(len(enter))[:, None, :] * (delta - delta[:1])[:, None, :, :]
    )
    return np.stack((persistent, temporary))


def prepare(folder):
    assert b.decoder.sha256_file(split.PATH) == prior.LOCK
    with np.load(split.PATH, allow_pickle=False) as f:
        enter = prior.flags(f["selected"])[0]["enter"]
        base = f["forecasts"][0, 0, 0]
        now = f["forecasts"][:, 0, 1]
    old = b.fresh.read(decay.PATH)
    assert trial.timing.digest(old) == trial.earlier.LOCK
    source = b.fresh.read(decay.activity.source.study.PATH)
    assert trial.timing.digest(source) == decay.activity.source.LOCK
    _, _, _, signals, _, hashes = split.review.trial.raw.inputs()
    assert hashes == old["proofs"] and set(signals) == set(READERS)
    ratio = timed.ratios(timed.inputs()[0])
    values = np.asarray(source["predictions"]).reshape(384, 64, 5)
    streams = np.stack([signals[m] for m in READERS]).reshape(len(READERS), 384, 64, 3)
    outputs = np.empty((2, len(NAMES), 384, 64))
    for g, row in enumerate(timed.timing.prior.records(folder, 4, 16)):
        mask = enter.reshape(384, 64)[g]
        if not mask.any():
            outputs[:, :, g] = base.reshape(384, 64)[g]
            continue
        none, paths, _ = split.review.spans(row)
        idle, live, _ = timed.adjust(none, paths, ratio)
        cells = decay.activity.indicator(idle, live)
        weights = decay.retention(np.asarray(old["distance"][g]), old["mean"])[0]
        writes = interventions(streams[:, g], mask, weights)
        outputs[:, :, g] = decay.activity.mix(
            values[g], split.review.predict(*cells, writes)
        )
    assert g == 383 and 0 <= outputs.min() <= outputs.max() <= 1
    pred = outputs.reshape(2, len(NAMES), *base.shape)
    np.testing.assert_allclose(pred[:, 0], np.stack([base, base]), atol=1e-12, rtol=0)
    first = enter & (enter.cumsum(-1) == 1)
    for i, name in enumerate(NAMES):
        np.testing.assert_allclose(pred[1, i][~enter], base[~enter], atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            pred[1, i][first], pred[0, i][first], atol=1e-12, rtol=0
        )
        if name in split.MODELS:
            np.testing.assert_allclose(
                pred[1, i][enter],
                now[split.MODELS.index(name)][enter],
                atol=1e-12,
                rtol=0,
            )
    return {
        "forecasts": pred,
        "names": np.array(NAMES),
        "entry": enter,
        "parent": np.array(prior.LOCK),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    result = prepare(parser.parse_args().folder)
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **result)
    with np.load(PATH, allow_pickle=False) as doc:
        for k, v in result.items():
            np.testing.assert_array_equal(doc[k], v)
    print(b.decoder.sha256_file(PATH), result["entry"].any(-1).sum())
