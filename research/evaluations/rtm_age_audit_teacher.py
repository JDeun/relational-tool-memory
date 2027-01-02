"""R1566. Use training causes as a partial target only during active changes."""

import argparse
from pathlib import Path

import numpy as np
import rtm_age_audit_residual as prior
import rtm_age_score as source
import torch

study, seal = prior.trial.study, prior.seal
train = study.train
PATH = seal.root / "rtm-autoresearch-1566-teacher.json.gz"


def soften(z, prob, y, ph):
    assert z.shape == (*y.shape, 2, 4, 2) and prob.shape == (*y.shape, 2)
    assert np.isin(ph, [0, 1, 2, 3, 4]).all() and np.isin(y, [0, 1]).all()
    q = prob[..., None, None]
    mixed = q * z + (1 - q) * z[:, :, ::-1]
    oracle, _, _ = prior.reference(mixed, (ph == 2)[..., None])
    actual = y[..., None]
    return np.where(
        np.isin(ph, [1, 2])[..., None], 0.5 * (actual + oracle.clip(0, 1)), actual
    )


def labels(block):
    raw = source.controls()
    y, ph = [
        np.concatenate([raw[k][i].reshape(-1, 64) for k in ("pairs", "mixed")])
        for i in (1, 2)
    ]
    assert y.shape == ph.shape == (192, 64)
    z = np.asarray(block["states"])
    prob = train.channel.reliability(np.asarray(block["pi"]))
    values = soften(z, prob, y, ph)
    target = torch.tensor(values, dtype=torch.float64).reshape(-1, 2)
    return target, {
        "original": seal.digest(y.astype(float).ravel().tolist()),
        "phase": seal.digest(ph.ravel().tolist()),
        "active": int(np.isin(ph, [1, 2]).sum()),
    }


def run(path):
    states = study.cause.prior.load(study.cause.STATES)
    target, meta = labels(states["train"])

    def choose(actual):
        assert meta["original"] == seal.digest(actual.tolist())
        return target

    doc = train.run(
        path, study.cause.combine, 1566, study.encoder(states), targets=choose
    )
    return doc | {"states": study.cause.STATES, "supervision": meta}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    doc = run(parser.parse_args().checkpoint)
    seal.b.fresh.write(PATH, doc)
    assert seal.b.fresh.read(PATH) == doc
    print(seal.sha(PATH))
