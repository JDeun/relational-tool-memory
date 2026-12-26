"""R894. Learn to estimate the value of reopening one past experience over the remaining requests."""

import argparse
from pathlib import Path

import numpy as np
import rtm_pair_trust_wait as wait
import torch

trial, b = wait.trial, wait.b
train = trial.infer.train
N = np.arange(8, 0, -1)


def value(x):
    r, off, on, _ = trial.choice.decode(x)
    return r * (1 - r) * (on - off) ** 2


def targets(x, t, y):
    _, off, on, p = trial.choice.decode(x)
    checked = np.where(t[:, None], on, off)
    gain = (p - y) ** 2 - (checked - y) ** 2
    utility = np.cumsum(gain[:, ::-1], axis=-1)[:, ::-1] / N
    np.testing.assert_allclose(
        utility, np.stack([gain[:, j:].mean(-1) for j in range(8)], axis=-1), atol=1e-12, rtol=0
    )
    return utility - value(x)


def prepare():
    fresh, _ = trial.published()
    assert trial.inputs.frozen() == fresh["frozen"]
    previous, key = trial.signed.published()
    old, _, raw = trial.periods.prepare(previous, key)
    assert old == b.fresh.read(trial.ROOT / "rtm-autoresearch-877-inputs.json.gz")
    pre = np.array([r["x"] for r in raw[:4]]).reshape(128, 8, 16)
    matched = 2 * pre[..., [10, 11, 14, 15]].sum(-1)
    t = matched[:, 0] > 0.5
    np.testing.assert_allclose(matched, np.broadcast_to(t[:, None], matched.shape), atol=1e-12, rtol=0)
    x = np.array([r["x"] for r in old["sets"][:4]]).reshape(128, 8, 16)
    y = np.array([r["y"] for r in old["sets"][:4]]).reshape(128, 8)
    delta = targets(x, t, y).reshape(4, 32, 8)
    rows = [r | {"y": v.tolist()} for r, v in zip(old["sets"][:4], delta, strict=True)]
    rows += old["sets"][4:] + fresh["sets"]
    assert len(rows) == 16 and all(set(r) == {"x", "version"} for r in rows[4:])
    bridges = {name: {k: v[k] for k in ("public", "layer", "bridge")} for name, v in fresh["frozen"].items()}
    return {
        "sets": rows,
        "bridges": bridges,
        "threshold": float(np.quantile(value(x)[:, 0], 0.75)),
        "run": 894,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = prepare()
    b.fresh.write(args.output, source)
    print(trial.digest(source), source["threshold"], flush=True)
