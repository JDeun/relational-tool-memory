"""R5502. Secondary transfer analysis of the R5473 signed evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_fixed as fixed
import rtm_carry_online_budget_confirmation_trial as trial
import torch

source = fixed.source
N = fixed.N
DEST = source.ROOT / "rtm-autoresearch-5502-confirmation-transfer.json"
TRIAL = source.ROOT / "rtm-autoresearch-5473-confirmation-trial.json"
KEY = "a86ea9ea84407766caf7d40c0eca410444a4141414cf70f40ae84c901b2ef815"
PUBLICATION = "cbb688981192a769db081e5b4485e7f04eccbe73"


def panel(x, y, masks):
    if (
        x.shape != (2, 2, 256, 64, N, 8, 2)
        or not np.isfinite(x).all()
        or y.shape != (256, 64)
        or not np.isin(y, (0, 1)).all()
        or set(masks) != set(trial.score.WINDOWS)
    ):
        raise ValueError("Unexpected trial layout")
    gains = np.where(y[None, None, :, :, None, None], x[..., 1], x[..., 0])
    blocks = (
        gains.reshape(2, 2, 2, 4, 32, 64, N, 8).mean((4, 5)).transpose(2, 3, 0, 1, 4, 5)
    )
    selectors = np.stack([masks[k] for k in trial.score.WINDOWS]).reshape(6, 2, -1)
    if selectors.dtype != bool or not selectors[0].all():
        raise ValueError("Invalid windows")
    totals = np.einsum(
        "wen,tuenjp->ewtujp", selectors.astype(float), gains.reshape(2, 2, 2, -1, N, 8)
    )
    return blocks, totals, selectors.sum(-1).T


def aggregate(records, ref):
    if len(records) != 4:
        raise ValueError("Expected four panels")
    parts, windows, counts = zip(*records, strict=True)
    blocks = np.stack(parts, 1)
    counts = np.sum(counts, axis=0)
    np.testing.assert_array_equal(counts, ref["counts"])
    guards = np.sum(windows, axis=0) / counts[:, :, None, None, None, None]
    harm = (guards[:, 1:] < -1e-12).sum((0, 1, 2, 3))
    env = blocks.mean((1, 2, 3, 4))
    np.testing.assert_allclose(guards[:, 0].mean((1, 2)), env, rtol=0, atol=1e-12)
    means = env.mean(0)
    errors = {
        k: float(abs(x[..., 4] - np.asarray(ref[k])[..., 0, 18, None]).max())
        for k, x in (("blocks", blocks), ("guards", guards))
    }
    if max(errors.values()) >= 1e-12:
        raise ValueError("R5473 direct2 mismatch")
    return {
        "means": means.tolist(),
        "byEnvironment": env.tolist(),
        "errors": errors,
        "harm": harm.tolist(),
        "target": ref["target"],
        "blocks": blocks.tolist(),
        "guards": guards.tolist(),
        "axes": {
            "blocks": "environment panel family schedule error name policy",
            "guards": "environment window schedule error name policy",
            "means": "name policy",
        },
        "pass": bool(
            means[0, 0] > max(means.ravel()[1:].max(), ref["target"]) and not harm[0, 0]
        ),
    }


def report(dest, trial_path):
    ref = json.loads(trial_path.read_text())
    assert (
        ref["run"] == 5473 and ref["publication"] == PUBLICATION and ref["seal"] == KEY
    )
    assert (
        tuple(ref["methods"]) == fixed.m.NAMES
        and tuple(ref["windows"]) == trial.score.WINDOWS
    )
    items = []
    for i in range(4):
        path = fixed.transfer.verify(trial.panel.panel(i).PATH)
        items.extend(trial.panel.b.fresh.read(path)["entries"])
    assert [x["version"] for x in items] == list(range(5400, 5432))
    with trial.context():
        head, files, labels = trial.prior.outcomes(items, KEY)
    assert (
        head == PUBLICATION and {str(k): v for k, v in files.items()} == ref["sources"]
    )
    path = dest / fixed.OUTPUT
    with np.load(path) as z:
        assert (
            str(z["registration"]) == fixed.REG
            and str(z["seal"]) == fixed.transfer.SEAL
        )
        assert (
            tuple(z["policies"]) == fixed.prev.POLICIES
            and tuple(z["names"]) == fixed.base.NAMES
        )
        sources = [
            fixed.transfer.INPUT,
            fixed.transfer.OUTPUT,
            fixed.base.DEST.name,
            fixed.prev.DEST.name,
        ]
        hashes = [source.sha(dest / name) for name in sources]
        assert hashes == list(z["sources"]) and hashes[2:] == [
            fixed.prev.LOCK,
            fixed.LOCK,
        ]
        records = [panel(z[f"conditional{i}"], *labels[i]) for i in range(4)]
    return {
        "run": 5502,
        "registrationSha256": fixed.REG,
        "publication": PUBLICATION,
        "trial": source.sha(trial_path),
        "conditional": source.sha(path),
        "inputs": hashes,
        "names": fixed.base.NAMES,
        "policies": fixed.prev.POLICIES,
        "windows": ref["windows"],
        "source": "R5473 secondary analysis after acquisition started",
        **aggregate(records, ref),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, default=source.ROOT)
    parser.add_argument("--trial", type=Path, default=TRIAL)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = report(args.dest, args.trial)
    fixed.prev.cache.write(args.dest / DEST.name, result)
    print(np.asarray(result["means"]) * 1e6, result["pass"])
