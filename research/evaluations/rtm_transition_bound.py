"""R986. Bound any constant mixture of four priors with online evidence updates."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_transition_score as score
import torch

model = score.model
LOGS = model.root / "rtm-autoresearch-986-log-evidence.json.gz"
THRESHOLD = 0.0005


def archive(folder):
    assert not LOGS.exists()
    z = []
    for v in model.replay.versions[4:]:
        with np.load(folder / f"transition-{v}.npz") as file:
            assert int(file["version"]) == v
            z.append(file["z"])
    doc = {
        "run": 986,
        "predictions": score.DIGEST,
        "logEvidence": np.concatenate(z).tolist(),
    }
    model.b.fresh.write(LOGS, doc)
    print(model.trial.digest(doc))


def bounds(v, z, numer, y, base):
    den = v @ z
    assert den.min() > 0
    p = (v @ numer) / den
    loss = (p - y) ** 2
    gains = base - loss.mean(-1)
    remainder = (
        np.ptp(den, axis=0) * np.ptp(loss, axis=0) / den.min(0) + np.ptp(p, axis=0) ** 2
    )
    return float(gains.max()), float(gains.max() + remainder.mean() / 4 + 1e-12)


def certify(z, p, y, limit=32768):
    z = np.exp(z - z.max(0))
    numer = z * p
    base = np.mean((p[0] - y) ** 2)
    active = [np.eye(4)]
    lower, upper = 0.0, 0.0
    splits, unresolved = 0, 0
    while active:
        v = active.pop()
        best, bound = bounds(v, z, numer, y, base)
        lower = max(lower, best)
        if bound < THRESHOLD or splits >= limit or lower >= THRESHOLD:
            upper = max(upper, bound)
            unresolved += int(bound >= THRESHOLD)
            continue
        dist = ((v[:, None] - v[None, :]) ** 2).sum(-1)
        i, j = np.unravel_index(dist.argmax(), dist.shape)
        for k in (i, j):
            child = v.copy()
            child[k] = (v[i] + v[j]) / 2
            active.append(child)
        splits += 1
    assert upper >= lower - 1e-12
    return {
        "splits": splits,
        "lower": lower,
        "upper": upper,
        "unresolved": unresolved,
        "excluded": upper < THRESHOLD,
    }


def report():
    mass = score.verify()
    doc = model.b.fresh.read(LOGS)
    assert doc["predictions"] == score.DIGEST
    assert (
        model.trial.digest(doc)
        == "b3a7b17de0360e41d7133149adbe9d0f57197cf11da24446f803c1aeeeee2b76"
    )
    z = np.array(doc["logEvidence"])
    assert z.shape == (384, 4, 64) and np.isfinite(z).all()
    k = np.stack([mass[key] for key in model.NAMES], axis=2).reshape(384, 4, 64, 3, 2)
    pi = model.b.fresh.read(model.PATH)["weights"]
    for name, w in (("uniform", np.full(4, 0.25)), ("learned", np.array(pi))):
        pred, _ = model.mix(k, z, w)
        np.testing.assert_allclose(
            pred.reshape(mass[name].shape), mass[name], atol=1e-10, rtol=0
        )
    _, _, _, y, _, _ = score.aligned.direct.load()
    p = k[..., 1].sum(-1)
    ref = json.loads((model.root / "rtm-autoresearch-985-transfer.json").read_bytes())
    for name, v in mass.items():
        losses = ((v[..., 1].sum(-1) - y) ** 2).mean((1, 2))
        np.testing.assert_allclose(
            losses,
            [
                ref["results"][name]["panels"][str(i)]["brier"]
                for i in score.aligned.direct.phases.IDS
            ],
            atol=1e-12,
            rtol=0,
        )

    def panels(x):
        return x.reshape(3, 128, 4, 64).transpose(0, 2, 1, 3).reshape(3, 4, -1)

    result = {
        i: certify(a, b, c.ravel())
        for i, a, b, c in zip(
            score.aligned.direct.phases.IDS, panels(z), panels(p), y, strict=True
        )
    }
    return {
        "run": 986,
        "heldTargets": y.size,
        "newTargets": 0,
        "logs": model.trial.digest(doc),
        "predictions": score.DIGEST,
        "panels": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.archive:
        archive(args.archive)
    else:
        model.b.decoder.print_report(report())
