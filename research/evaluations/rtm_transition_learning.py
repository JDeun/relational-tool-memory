"""R984. Learn transition similarity from observed inspections, with no target labels."""

import argparse
from pathlib import Path

import numpy as np
import rtm_aligned_evidence as replay
import torch

b, trial, root = replay.b, replay.trial, replay.root
NAMES = ("independent", "distinct", "near", "far")
PATH = root / "rtm-autoresearch-984-transitions.json.gz"


def kernels(weights):
    pi = weights.prior.numpy()
    x = weights.models[0].sqrt().permute(1, 0, 2, 3).reshape(len(pi), -1).numpy()
    d = np.maximum(0, 1 - x @ x.T / 32)
    np.testing.assert_allclose(np.diag(d), 0, atol=1e-12)
    mask = ~np.eye(len(pi), dtype=bool)
    h = float(np.median(d[mask]))
    assert h > 0
    out = [np.tile(pi, (len(pi), 1))]
    for scale in [0, -1, 1]:
        z = np.exp(scale * d / h) * mask * pi
        out.append(0.9 * z / z.sum(-1, keepdims=True) + 0.1 * pi)
    k = np.stack(out)
    assert np.isfinite(k).all() and k.min() > 0
    np.testing.assert_allclose(k.sum(-1), 1, atol=1e-12, rtol=0)
    return k, h


def observe(case, kernel):
    initial, rows, ledger = case
    model = replay.states.state(initial)
    model.entry = 0.5 * torch.from_numpy(kernel)[None].expand(2, -1, -1)
    x, log_z = [], []
    for step, row in enumerate(rows):
        x.append(replay.credit.factor(model, *row, ledger.get(step)))
        log_z.append(float(model.normalizer))
    return torch.stack(x).numpy(), np.log(log_z).cumsum()


def make(folder, first, last):
    original = replay.original()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    k, h = kernels(weights)
    for i, v, entry, flags in replay.entries(first, last):
        file = folder / f"transition-{v}.npz"
        assert not file.exists()
        cases = replay.states.initial_states(weights, entry, i, flags, 2)
        rows = [
            list(zip(*(observe(case, m) for m in k), strict=True)) for case in cases
        ]
        x, z = map(np.asarray, zip(*rows, strict=True))
        assert x.shape == (32, 4, 64, 3, 2) and z.shape == (32, 4, 64)
        assert np.isfinite(z).all() and x.min() >= 0
        error = float(abs(x[:, 0] - np.asarray(original["sets"][i]["x"])).max())
        assert error <= 1e-10
        np.testing.assert_allclose(x.sum((-1, -2)), 1, rtol=0, atol=1e-12)
        np.savez_compressed(file, x=x, z=z, version=v, h=h, error=error)
        print(v, h, error, flush=True)


def responsibility(logs, pi):
    a = logs + np.log(pi)
    log_likelihood = np.logaddexp.reduce(a, axis=-1)
    return np.exp(a - log_likelihood[..., None]), log_likelihood


def train(z):
    assert z.shape == (128, 4)
    pi = np.full(4, 0.25)
    history = []
    for _ in range(64):
        resp, ll = responsibility(z, pi)
        history.append(float(ll.sum() + np.log(pi).sum()))
        counts = resp.sum(0) + 1
        pi = counts / counts.sum()
    assert np.min(np.diff(history)) >= -1e-9
    return pi, history


def mix(x, z, pi):
    r, ll = responsibility(z.swapaxes(-1, -2), pi)
    return np.einsum("ntk,nktij->ntij", r, x), ll


def assemble(folder):
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    k, h = kernels(weights)
    xs, zs, errors = [], [], []
    for v in replay.versions:
        with np.load(folder / f"transition-{v}.npz") as archive:
            assert int(archive["version"]) == v and float(archive["h"]) == h
            xs.append(archive["x"])
            zs.append(archive["z"])
            errors.append(float(archive["error"]))
    x, z = np.concatenate(xs), np.concatenate(zs)
    assert x.shape == (512, 4, 64, 3, 2) and z.shape == (512, 4, 64)
    pi, history = train(z[:128, :, -1])
    learned, ll = mix(x, z, pi)
    uniform, _ = mix(x, z, np.full(4, 0.25))
    combined = np.einsum("k,kij->ij", pi, k)
    drifts = []
    for i, v, entry, flags in replay.entries(0, 16):
        first = next(replay.states.initial_states(weights, entry, i, flags, 2))
        one, log = observe(first, combined)
        drifts.append(
            [
                float(abs(one - learned[32 * i]).max()),
                float(abs(log - ll[32 * i]).max()),
            ]
        )
    assert np.max(drifts) <= 1e-10 and max(errors) <= 1e-10
    preds = dict(zip(NAMES, x.swapaxes(0, 1), strict=True)) | {
        "uniform": uniform,
        "learned": learned,
    }
    stats = {
        "run": 984,
        "source": replay.direct.DIGEST,
        "newTargets": 0,
        "train": 128,
        "held": 384,
        "bandwidth": h,
        "names": list(NAMES),
        "weights": pi.tolist(),
        "objective": history,
        "originalMax": max(errors),
        "collapsedMax": np.max(drifts, axis=0).tolist(),
    }
    return stats | {
        "trainLogs": z[:128, :, -1].tolist(),
        "predictions": {key: value[128:].tolist() for key, value in preds.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--range", nargs=2, type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.range:
        make(args.folder, *args.range)
    else:
        assert not PATH.exists()
        doc = assemble(args.folder)
        b.fresh.write(PATH, doc)
        b.decoder.print_report(
            {k: v for k, v in doc.items() if k not in ("predictions", "trainLogs")}
            | {"digest": trial.digest(doc)}
        )
