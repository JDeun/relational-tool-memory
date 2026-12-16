"""R864. Transfer the frozen R861 verification score to different signed targets."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_confirm_trial as signed
import rtm_pair_information_bound as bound
import torch

trial, b, ROOT = signed.trial, signed.b, signed.ROOT
panel = bound.panel


def held():
    s, key = signed.published()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    assert weights.digest == s["weights"]
    raw, labels, values, novel = [], [], [], []
    ref = json.loads((ROOT / "rtm-autoresearch-848-score.json").read_bytes())
    assert ref["commitment"] == key
    for i, v in enumerate(trial.COHORTS):
        entry = s["entries"][str(v)]
        row, x, flags = trial.features(v, weights, entry["data"])
        assert row == s["batch"]["sets"][i]
        prior, off, on, support = signed.pair.branches(x)
        checked = np.where(flags[:, :, None, :], on, off)
        np.testing.assert_allclose(
            np.stack(signed.pair.align(prior, off, on, support, checked)), entry["pairs"], atol=1e-10, rtol=0
        )
        raw.append(panel.design(x, flags))
        novel.append(row["novel"])
        post = trial.update.encode(x, flags[:, :, None, :])[..., 1, :]
        r, low, high, _ = panel.policy.temporal.trust.decode(post)
        base = low + r * (high - low)
        np.testing.assert_allclose(base, checked, rtol=0, atol=1e-12)
        full = np.where(flags[:, :, None, ::-1], high, low)
        np.testing.assert_allclose(full[..., 0], full[..., 1], rtol=0, atol=1e-12)
        values.append((r * (1 - r) * (high - low) ** 2)[:, :, 1:].mean(2).reshape(32, 8))
        path = signed.outcome_path(v)
        assert b.decoder.sha256_file(path) == ref["outcomes"][str(v)]
        result = b.fresh.read(path)
        assert result["run"] == v and result["seal"] == key
        with trial.active(v):
            y = signed.study.run.outcomes(result | {"sealed": entry})[:, None, 1:8, None]
        labels.append(np.stack([((a[:, :, 1:] - y) ** 2).mean(2).reshape(32, 8) for a in (base, full)]))
    return np.stack(raw, axis=1), np.stack(labels, axis=1), np.array(novel, bool), np.stack(values)


def prepare(path):
    inputs = panel.rows(held()[0])
    assert len(inputs) == 4096 // 2
    # Include frozen train rows alongside transfer rows for an exact replication check.
    previous = b.fresh.read(ROOT / "rtm-autoresearch-860-inputs.json.gz")["rows"]
    old = np.array([v[1] for v in previous]).reshape(2, 8, 32, 8, 16)
    new = np.array([v[1] for v in inputs]).reshape(2, 4, 32, 8, 16)
    batch = panel.rows(np.concatenate([old[:, :4], new], axis=1))
    b.fresh.write(path, {"rows": batch})
    print(len(batch), signed.digest(batch))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    torch.set_num_threads(1)
    prepare(parser.parse_args().output)
