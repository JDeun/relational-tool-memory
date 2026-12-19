"""R1570. Keep observations while bounding the lifetime of learned scores."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_expiry as trial
import torch

prior, b, root = trial.prior, trial.b, trial.root
state = trial.replay.state
PATH = root / "rtm-autoresearch-1570-window.json.gz"


def window(row, s, age):
    m, n, c = s.shape
    assert c == 3 and 1 <= age <= n
    schedule = np.zeros((1 + m * age, n), dtype=bool)
    t = np.arange(n)
    schedule[1:] = np.tile(np.arange(age)[:, None] == t % age, (m, 1))
    all_s = np.concatenate((np.zeros_like(s[:1]), np.repeat(s, age, axis=0)))
    p = state.kernel(row, all_s, restart=schedule)[2][..., 1].sum(-1)
    # The oldest copy was reset at t-age+1 or is still on its initial pass.
    index = 1 + np.arange(m)[:, None] * age + (t + 1) % age
    return p[0], p[index, t]


def reference(row, s, age):
    out = []
    for t in range(s.shape[1]):
        scores = np.zeros_like(s)
        start = max(0, t - age + 1)
        scores[:, start : t + 1] = s[:, start : t + 1]
        out.append(state.kernel(row, scores)[2][:, t, :, 1].sum(-1))
    return np.stack(out, axis=1)


def run(folder):
    data, manifest, x, signals, expected, hashes = trial.inputs()
    start = perf_counter()
    s = np.stack(list(signals.values())).reshape(len(signals), 12, 32, 64, 3)
    undo = s.copy()
    undo[:, :, :, 31] = 0
    restored = undo.copy()
    restored[:, :, :, 31] = s[:, :, :, 31]
    combined = np.concatenate((s, undo, restored))
    values = np.empty(combined.shape[:-1])
    removed = np.empty(s.shape[1:-1])
    referr = 0.0
    for i, item in enumerate(data["sets"][4:]):
        v = item["version"]
        factors = state.factors.load(folder, v)
        assert state.factors.digest(factors) == manifest["versions"][str(v)]["factors"]
        for g, row in enumerate(zip(*factors, strict=True)):
            scores = combined[:, i, g]
            base, p = window(row, scores, 4)
            removed[i, g] = base
            values[:, i, g] = p
            if g == 0:
                referr = max(
                    referr,
                    float(abs(reference(row, scores[: len(s)], 4) - p[: len(s)]).max()),
                )
        print(v, flush=True)
    assert referr <= 1e-12
    np.testing.assert_allclose(
        removed.reshape(trial.replay.shape), x[..., 1].sum(-1), rtol=0, atol=1e-12
    )
    pred, rev, rest = np.split(values.reshape(len(combined), *trial.replay.shape), 3)
    checks = {}
    for i, name in enumerate(signals):
        delta = abs(pred[i] - rev[i])
        checks[name] = {
            "fullPrefix": float(
                abs(pred[i, :, :, :4] - np.array(expected[name])[..., :4]).max()
            ),
            "before": float(delta[:, :, :31].max()),
            "after": float(delta[:, :, 35:].max()),
            "restore": float(abs(pred[i] - rest[i]).max()),
        }
        assert max(checks[name].values()) <= 1e-12
        checks[name]["atRemoval"] = int((delta[:, :, 31] > 1e-12).sum())
        assert checks[name]["atRemoval"] > 0
    assert 0 <= values.min() <= values.max() <= 1
    print("replaySeconds", perf_counter() - start, flush=True)
    return {
        "run": 1570,
        "parent": trial.LOCK,
        "proofs": hashes,
        "independentReplayMax": referr,
        "checks": checks,
        "predictions": dict(zip(signals, pred.tolist(), strict=True)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = run(parser.parse_args().folder)
    b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(prior.digest(doc), doc["checks"], doc["independentReplayMax"])
