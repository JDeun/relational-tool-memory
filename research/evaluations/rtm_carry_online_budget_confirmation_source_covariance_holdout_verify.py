"""Verify blind holdout writes before consuming outcome files."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance_holdout as data
import rtm_carry_online_budget_confirmation_source_covariance_transfer as transfer
import rtm_carry_online_budget_confirmation_source_covariance_verify as audit

live = transfer.live
score = audit.score
TRAINED = (
    "6726548dfef36520e35ebf603a1785b06a3b6a62d9fada91229f867cf8af365f",
    "683210bf6e5c22f904db64e156c5b861aa6c53625d1f28c5845a9b33cf8b09c3",
)
INPUTS = "ec0942c8b6aa65fc8f00a9cebf4559efd4c689c0e342aa3072a717fcca7c651a"


def verify(name, path):
    b = score.BONES.index(name)
    model = score.path(5759 + b, "class-" + name)
    score.source.prev.verify(model, TRAINED[b])
    score.source.prev.verify(data.DEST, INPUTS)
    observed = score.verify_pair(path)
    base = score.verify_pair(model)
    source = score.verify_pair(data.DEST)
    with np.load(data.DEST.with_suffix(".npz")) as f:
        inputs = {k: f[k] for k in live.TENSORS}
    with np.load(model.with_suffix(".npz")) as f:
        params = {k: f[k] for k in ("encoder", "weight")}
    n = len(inputs["base"])
    score.check_live(observed["live"], name)
    if (
        observed["live"]["revision"] != base["live"]["revision"]
        or observed["live"]["hiddenBlockRows"] != n * 81
    ):
        raise ValueError("Changed model revision or compute budget")
    expected = {
        "name": name,
        "run": transfer.RUN[name],
        "registration": data.REG,
        "sizes": source["sizes"],
        "seeds": live.SEEDS,
        "batchSeeds": live.BATCH,
        "arms": live.ARMS,
        "parameters": 272,
        "steps": 48,
        "inputDigest": source["raw"],
        "weightsDigest": base["raw"],
        "trainedRun": live.RUN[name],
        "trainingRegistration": live.REG,
    }
    with np.load(path.with_suffix(".npz")) as f:
        for k, v in expected.items():
            np.testing.assert_array_equal(observed[k], v)
            np.testing.assert_array_equal(f[k], v)
        for key, suffix in transfer.OUTPUTS.items():
            a = f[key]
            if (
                a.dtype != np.float64
                or a.shape != (n, 3, 8, 3, *suffix)
                or not np.isfinite(a).all()
            ):
                raise ValueError("Invalid saved tensor")
            params[key] = a
    return audit.check_arrays(params, inputs), params["logits"]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=live.RUN)
    p.add_argument("path", type=Path)
    a = p.parse_args()
    print(verify(a.name, a.path)[0])
