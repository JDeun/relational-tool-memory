"""R1580. Review each past cause separately using only subsequent observations."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_corners as trial
import torch

prior, b, root = trial.prior, trial.b, trial.root
PATH = root / "rtm-autoresearch-1580-review.json.gz"
NAMES = ("review", "recent", "opposed", "past", "change", "fault")
TOL = 1e-10


def spans(row):
    n = len(row[-1])
    table = trial.intervals.build(row, 0, n)
    i, j = np.triu_indices(n)
    paths = np.zeros((n, 2, n, n, 2))
    paths[:, :, i, j] = table[:, 1:].reshape(n, 2, -1, 2)
    # For an inclusive span, active mass equals starts through j minus ends before j.
    mass = paths.sum(-1)
    p = mass.sum(-1).cumsum(-1)
    p[:, :, 1:] -= mass.sum(-2).cumsum(-1)[:, :, :-1]
    assert p.min() >= -1e-12 and p.sum(1).max() <= 1 + 1e-12
    return table[:, 0], paths, p.clip(0, 1)


def policy(p, s):
    n = p.shape[0]
    assert p.shape == (n, 2, n) and s.shape[1:] == (n, 3)
    t = np.arange(n)
    diff = (s[..., 1:] - s[..., :1]).transpose(0, 2, 1)
    past = t[:, None] > t
    now = t[:, None] == t
    normal = 1 - p.sum(1)
    initial = p[t, :, t].T
    shift = p * normal[t, t] - normal[:, None, :] * initial
    support = shift[None] * np.sign(diff[:, None])
    keep = (support > TOL) & past[:, None, :]
    reject = (support < -TOL) & past[:, None, :]
    current = now[:, None, :]
    masks = np.stack(
        (
            keep | current,
            (keep & ((t[:, None] - t < 4)[:, None, :])) | current,
            reject | current,
            keep,
            (keep & np.array([[True], [False]])) | current,
            (keep & np.array([[False], [True]])) | current,
        ),
        axis=1,
    )
    return masks * diff[:, None, None], keep


def predict(none, paths, values):
    # Span [i,j] takes exp(prefix[j+1]) / exp(prefix[i]).
    n = len(none)
    assert values.shape[-3:] == (n, 2, n)
    flat = values.reshape(-1, n, 2, n)
    prefix = np.concatenate((np.zeros_like(flat[..., :1]), flat.cumsum(-1)), axis=-1)
    assert abs(prefix).max() < 300
    left = np.exp(-prefix[..., :-1]).transpose(1, 2, 0, 3)
    right = np.exp(prefix[..., 1:]).transpose(1, 2, 0, 3)
    by_end = (left @ paths.reshape(n, 2, n, n * 2)).reshape(n, 2, len(flat), n, 2)
    joint = np.einsum("tcajy,tcaj->aty", by_end, right) + none
    return (joint[..., 1] / joint.sum(-1)).reshape(*values.shape[:-3], n)


def evaluate(row, s, verify=False):
    none, paths, p = spans(row)
    values, keep = policy(p, s)
    predictions = predict(none, paths, values)
    if verify:
        removed = s.copy()
        removed[:, 31] = 0
        alt = predict(none, paths, policy(p, removed)[0][:, 0])
        np.testing.assert_allclose(
            alt[:, :31], predictions[:, 0, :31], atol=1e-12, rtol=0
        )
        removed[:, 31] = s[:, 31]
        restored = predict(none, paths, policy(p, removed)[0][:, 0])
        np.testing.assert_allclose(restored, predictions[:, 0], atol=1e-12, rtol=0)
        changed = (abs(alt - predictions[:, 0]) > 1e-12).sum(-1)
    else:
        changed = np.zeros(len(s), dtype=int)
    return predictions, keep, changed


def prepare(folder):
    data, manifest, _, signals, _, hashes = trial.raw.inputs()
    start = perf_counter()
    s = np.stack(list(signals.values())).reshape(len(signals), 12, 32, 64, 3)
    z = np.empty((*s.shape[:-2], len(NAMES), 64))
    counts = np.zeros((len(s), 2, 3), dtype=np.int64)
    changed = np.zeros(len(s), dtype=np.int64)
    digest = hashlib.sha256()
    for i, entry in enumerate(data["sets"][4:]):
        v = entry["version"]
        factors = trial.intervals.state.factors.load(folder, v)
        assert (
            trial.intervals.state.factors.digest(factors)
            == manifest["versions"][str(v)]["factors"]
        )
        for g, row in enumerate(zip(*factors, strict=True)):
            z[:, i, g], keep, delta = evaluate(row, s[:, i, g], verify=True)
            changed += delta
            digest.update(np.packbits(keep).tobytes())
            seen = np.maximum.accumulate(keep, axis=1)
            counts[:, :, 0] += keep.sum((1, 3))
            counts[:, :, 1] += (keep[:, :-1] & ~keep[:, 1:]).sum((1, 3))
            counts[:, :, 2] += (seen[:, :-1] & ~keep[:, :-1] & keep[:, 1:]).sum((1, 3))
        print(v, perf_counter() - start, flush=True)
    assert z.min() >= 0 and z.max() <= 1 and changed.min() > 0
    models = {}
    for j, m in enumerate(signals):
        preds = {
            name: z[j, :, :, h, :].reshape(trial.raw.replay.shape).tolist()
            for h, name in enumerate(NAMES)
        }
        models[m] = {
            "predictions": preds,
            "counts": counts[j].tolist(),
            "affected": int(changed[j]),
        }
    return {
        "run": 1580,
        "models": models,
        "masks": digest.hexdigest(),
        "proofs": hashes,
        "parent": trial.raw.LOCK,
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
        prior.digest(doc),
        {m: (d["counts"], d["affected"]) for m, d in doc["models"].items()},
    )
