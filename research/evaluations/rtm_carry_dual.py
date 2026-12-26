"""R1618. Route each request to a temporary or persistent write before reading it."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_timed_cause as prior
import torch

b, timing = prior.b, prior.timing
split = prior.previous.study.split
decay, timed = split.decay, split.timed
PATH = split.study.internal.root / "rtm-autoresearch-1618-dual.npz"
READERS = (*split.MODELS, "linear", "bilinear", "off")
POLICIES = ("before", "after", "lag")


def route(before, after):
    assert before.shape == after.shape
    last = np.zeros_like(after)
    last[..., 1:] = after[..., :-1]
    out = np.stack((before, after, last)) >= 0.5
    out[..., 0] = False
    return out


def combine(mask, instant, persistent):
    return np.where(mask, persistent, instant)


def temporary(base):
    frozen = b.fresh.read(timing.trial.archive(1114))
    ref = b.fresh.read(timing.trial.archive(1113))
    assert (
        timing.digest(frozen) == prior.LOCK and timing.digest(ref) == timing.LOCKS[1113]
    )
    snapshots = [frozen["predictions"][m + "_cause"] for m in split.MODELS]
    snapshots.extend(
        ref["predictions"]["canonical" + m + "_cause"] for m in ("Linear", "Bilinear")
    )
    return np.stack([*snapshots, base])


def prepare(folder):
    old = b.fresh.read(decay.PATH)
    assert timing.digest(old) == split.study.earlier.LOCK
    source = b.fresh.read(decay.activity.source.study.PATH)
    assert timing.digest(source) == decay.activity.source.LOCK
    _, _, _, signals, _, hashes = split.review.trial.raw.inputs()
    assert hashes == old["proofs"]
    data, x = timing.trial.read()
    mix, base = timed.inputs()
    weight = timed.ratios(mix)
    before = np.asarray([r["before"] for r in data["sets"][4:]]).reshape(384, 64, 3, 2)
    after = x.numpy().reshape(before.shape)
    gates = route(*(z[:, :, 1:].sum((-1, -2)) for z in (before, after)))
    instant = temporary(base)
    inputs = np.stack([signals[m] for m in READERS[:-1]]).reshape(5, 384, 64, 3)
    s = np.concatenate((inputs, np.zeros_like(inputs[:1])))
    values = np.asarray(source["predictions"]).reshape(384, 64, 5)
    out = np.empty((4, 6, 384, 64))
    for g, row in enumerate(timed.timing.prior.records(folder, 4, 16)):
        none, paths, _ = split.review.spans(row)
        idle, live, _ = timed.adjust(none, paths, weight)
        cells = decay.activity.indicator(idle, live)
        weights = decay.retention(np.asarray(old["distance"][g]), old["mean"])[:1]
        active = np.vstack((gates[:, g], np.ones(64, dtype=bool)))
        scores = s[None, :, g] * active[:, None, :, None]
        rates = decay.predict(cells, scores.reshape(-1, 64, 3), weights)[:, 0].reshape(
            4, 6, 64
        )
        out[:, :, g] = decay.activity.mix(values[g], rates)
        if g % 32 == 0:
            altered = scores.copy()
            altered[:, :, 31:] = 0
            alt = decay.predict(cells, altered.reshape(-1, 64, 3), weights)[
                :, 0
            ].reshape(4, 6, 64)
            np.testing.assert_allclose(
                rates[:, :, :31], alt[:, :, :31], atol=1e-12, rtol=0
            )
    assert g == 383 and 0 <= out.min() <= out.max() <= 1
    out = out.reshape(4, 6, *base.shape)
    for j, m in enumerate(READERS[:-1]):
        np.testing.assert_allclose(
            out[-1, j], old["models"][m]["outputs"]["observed"], atol=1e-12, rtol=0
        )
    for z in out[:, -1]:
        np.testing.assert_allclose(z, base, atol=1e-12, rtol=0)
    gates = gates.reshape(3, *base.shape)
    return {
        "readers": np.array(READERS),
        "policies": np.array(POLICIES),
        "gates": gates,
        "instant": instant,
        "persistent": out[:3],
        "always": out[-1],
        "temporarySource": np.array(prior.LOCK),
        "carrySource": np.array(split.study.earlier.LOCK),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    result = prepare(parser.parse_args().folder)
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **result)
    with np.load(PATH, allow_pickle=False) as data:
        for k, v in result.items():
            np.testing.assert_array_equal(data[k], v)
    print(b.decoder.sha256_file(PATH), result["gates"].sum((1, 2, 3)))
