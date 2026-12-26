"""R1573. Extremal predictions for four independently attenuated corrections."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_expiry as raw
import rtm_carry_intervals as intervals
import rtm_carry_window_score as previous
import torch

prior, b, root = raw.prior, raw.b, raw.root
PATH = root / "rtm-autoresearch-1573-corners.json.gz"
BITS = (np.arange(16)[:, None] >> np.arange(4)) & 1


def compress(row):
    # Bit zero denotes the current step. An earlier span can disappear entirely.
    n = len(row[-1])
    joint = intervals.build(row, 0, n)
    i, j = np.triu_indices(n)
    out = np.zeros((n, 2, 16, 2))
    for t in range(n):
        mask = np.zeros(len(i), dtype=int)
        for lag in range(4):
            mask += ((i <= t - lag) & (j >= t - lag)) << lag
        for cause, entries in enumerate(joint[t, 1:].reshape(2, len(i), 2)):
            for target in range(2):
                out[t, cause, :, target] = np.bincount(
                    mask, weights=entries[:, target], minlength=16
                )
    out[:, 0, 0] += joint[:, 0]
    np.testing.assert_allclose(out.sum((1, 2, 3)), 1, rtol=0, atol=1e-10)
    return out


def recent(s):
    diff = s[..., 1:] - s[..., :1]
    result = np.zeros((*diff.shape, 4))
    for lag in range(4):
        result[..., lag:, :, lag] = (
            diff[..., : diff.shape[-2] - lag, :] if lag < diff.shape[-2] else 0
        )
    return result


def corners(dist, s):
    # For each cause and each subset of the active span, the multiplier
    # is exp(sum of the corresponding scores relative to the normal cause).
    z = recent(s) @ BITS.T
    index = np.arange(16)[:, None] & np.arange(16)
    logits = z[..., index]
    w = np.exp(logits - logits.max((-3, -1), keepdims=True))
    values = np.einsum("mtcaj,tcjy->mtay", w, dist)
    return values[..., 1] / values.sum(-1)


def summary(a):
    assert 0 <= a.min() <= a.max() <= 1
    data = {}
    for age in range(1, 5):
        z = a[..., : 1 << age]
        data[str(age)] = {
            "lo": z.min(-1).tolist(),
            "hi": z.max(-1).tolist(),
            "left": z.argmin(-1).tolist(),
            "right": z.argmax(-1).tolist(),
        }
    return {
        "sha256": hashlib.sha256(a.astype("<f8").tobytes()).hexdigest(),
        "limits": data,
    }


def prepare(folder):
    data, manifest, x, signals, _, hashes = raw.inputs()
    start = perf_counter()
    window = b.fresh.read(previous.trial.PATH)
    assert prior.digest(window) == previous.LOCK
    s = np.stack(list(signals.values())).reshape(len(signals), 12, 32, 64, 3)
    values = np.empty((*s.shape[:-1], 16))
    for i, entry in enumerate(data["sets"][4:]):
        v = entry["version"]
        factors = intervals.state.factors.load(folder, v)
        assert (
            intervals.state.factors.digest(factors)
            == manifest["versions"][str(v)]["factors"]
        )
        for g, row in enumerate(zip(*factors, strict=True)):
            values[:, i, g] = corners(compress(row), s[:, i, g])
        print(v, flush=True)
    reports = {}
    for name, a in zip(
        signals, values.reshape(len(s), *raw.replay.shape, 16), strict=True
    ):
        expected = (
            x[..., 1].sum(-1),
            raw.replay.direct.forecast(x, signals[name]),
            np.array(window["predictions"][name]),
        )
        errors = [
            float(abs(a[..., j] - p).max())
            for j, p in zip((0, 1, 15), expected, strict=True)
        ]
        assert max(errors) < 1e-12
        reports[name] = summary(a) | {"maxErrors": errors}
    print(perf_counter() - start, flush=True)
    return {
        "run": 1573,
        "forecasts": previous.LOCK,
        "proofs": hashes,
        "models": reports,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare(parser.parse_args().folder)
    b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(prior.digest(doc), {m: d["maxErrors"] for m, d in doc["models"].items()})
