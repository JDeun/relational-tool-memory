"""R1611. Separate current writes from retained ones without looking ahead."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_select_score as earlier
import torch

study, b = earlier.study, earlier.b
timed, review, decay = study.timed, study.review, study.study
PATH = study.internal.root / "rtm-autoresearch-1611-split.npz"
NAMES = ("direct", "selected", "late")
MODELS = study.internal.MODELS


def cross(streams, weights):
    # [model, past policy, current policy, read time, cause, write time]
    n = len(weights)
    assert weights.shape == (n, n) and not np.triu(weights, 1).any()
    assert (weights.diagonal() == 1).all() and streams.shape[-2:] == (n, 3)
    delta = (streams[..., 1:] - streams[..., :1]).swapaxes(-2, -1)
    past = np.tril(weights, -1)[:, None, :] * delta[:, :, None, None, :, :]
    now = np.eye(n)[:, None, :] * delta[:, None, :, None, :, :]
    return past + now


def prepare(folder):
    doc = b.fresh.read(study.PATH)
    assert study.timing.digest(doc) == earlier.LOCK
    old = b.fresh.read(decay.PATH)
    assert study.timing.digest(old) == study.earlier.LOCK
    source = b.fresh.read(decay.activity.source.study.PATH)
    assert study.timing.digest(source) == decay.activity.source.LOCK
    _, _, _, signals, _, hashes = review.trial.raw.inputs()
    assert hashes == old["proofs"]
    ratio = timed.ratios(timed.inputs()[0])
    values = np.asarray(source["predictions"]).reshape(384, 64, 5)
    p = np.asarray(source["mass"])[..., 1:].sum(-1).reshape(384, 64)
    high = np.asarray(doc["selected"])
    streams = {m: np.asarray(s).reshape(384, 64, 3) for m, s in signals.items()}
    outputs = np.empty((384, 3, 3, 3, 64))
    for g, row in enumerate(timed.timing.prior.records(folder, 4, 16)):
        none, paths, _ = review.spans(row)
        idle, live, _ = timed.adjust(none, paths, ratio)
        cells = decay.activity.indicator(idle, live)
        weights = decay.retention(np.asarray(old["distance"][g]), old["mean"])[0]
        s, selected, _ = study.choose(p[g], {m: z[g] for m, z in streams.items()})
        np.testing.assert_array_equal(selected, high.reshape(384, 64)[g])
        signal = s.reshape(3, len(study.NAMES), 64, 3)[
            :, [study.NAMES.index(k) for k in NAMES]
        ]
        writes = cross(signal, weights)
        pred = review.predict(*cells, writes)
        outputs[g] = decay.activity.mix(values[g], pred)
        if g % 32 == 0:
            altered = signal.copy()
            altered[:, :, 31:] = 0
            alt = cross(altered, weights)
            np.testing.assert_array_equal(alt[:, :, :, :31], writes[:, :, :, :31])
            np.testing.assert_allclose(
                review.predict(*cells, alt)[..., :31],
                pred[..., :31],
                atol=1e-12,
                rtol=0,
            )
    assert g == 383 and 0 <= outputs.min() <= outputs.max() <= 1
    out = outputs.transpose(1, 2, 3, 0, 4).reshape(3, 3, 3, *high.shape)
    for j, m in enumerate(MODELS):
        for i, k in enumerate(NAMES):
            np.testing.assert_allclose(
                out[j, i, i], doc["models"][m]["outputs"][k], rtol=0, atol=1e-12
            )
    return {
        "parent": np.array(earlier.LOCK),
        "forecasts": out,
        "models": np.array(MODELS),
        "policies": np.array(NAMES),
        "selected": high,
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
    print(b.decoder.sha256_file(PATH))
