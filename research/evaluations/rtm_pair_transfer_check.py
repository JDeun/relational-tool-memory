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
    new = held()[0]
    # Include frozen train rows alongside transfer rows for an exact replication check.
    previous = b.fresh.read(ROOT / "rtm-autoresearch-860-inputs.json.gz")["rows"]
    old = np.array([v[1] for v in previous]).reshape(2, 8, 32, 8, 16)
    batch = panel.rows(np.concatenate([old[:, :4], new], axis=1))
    b.fresh.write(path, {"rows": batch})
    print(len(batch), signed.digest(batch))


def data():
    raw, (base, full), novel, values = held()
    old, _, _, target = panel.samples(with_value=True)
    batch = np.concatenate([old[:, :4], raw], axis=1)
    assert panel.rows(batch) == b.fresh.read(ROOT / "rtm-autoresearch-864-inputs.json.gz")["rows"]
    return batch, target[:4], base, full, novel, values


def model(path, raw):
    proof = b.fresh.read(path)
    name = proof["model"]
    assert name in panel.policy.MODELS and proof["input"] == signed.digest(panel.rows(raw))
    ref = json.loads((ROOT / "rtm-autoresearch-860-balanced.json").read_bytes())
    prior = ROOT / f"rtm-autoresearch-860-{name}.json.gz"
    assert b.decoder.sha256_file(prior) == ref["models"][name]["sha256"]
    old = b.fresh.read(prior)
    assert all(proof[k] == old[k] for k in ("bridge", "report", "public", "geometry", "calibration"))
    clean = sum(v["cases"] for v in proof["ordinary"].values()) == 612 and all(
        v["maxLogitDelta"] == 0 for v in proof["ordinary"].values()
    )
    state = panel.fit.states(proof, raw.shape)
    previous = panel.fit.states(old, raw.shape)
    for k, v in state.items():
        np.testing.assert_array_equal(v[:, :4], previous[k][:, :4])
    return name, state, clean


def run(paths, inputs):
    raw, target, base, full, novel, values = inputs
    maximum = bound.ceiling(values)
    models = {}
    diagnostics = {}
    common = {}
    for path in paths:
        name, states, clean = model(path, raw)
        scores = bound.trained.policy_scores(raw, states, target, False)
        stats = panel.evaluate(scores, base, full, novel, clean)
        models[name] = stats | {"sha256": b.decoder.sha256_file(path)}
        for k in ("linear", "value", "internal"):
            key = name if k == "internal" else k
            probs = panel.allocation(scores[k])
            if key in common:
                np.testing.assert_array_equal(probs, common[key])
                continue
            common[key] = probs
            diagnostics[key] = bound.account(probs, values, base - full, maximum)
    assert tuple(sorted(models)) == panel.policy.MODELS
    difference = (common["linear"] - common["value"]) * (base - full)
    headroom = diagnostics["value"]["headroom"]
    return {
        "run": 864,
        "newTargets": 0,
        "heldTargets": 896,
        "checks": 32,
        "sameTrainingProjections": True,
        "inputDigest": signed.digest(panel.rows(raw)),
        "models": models,
        "gainVsNone": diagnostics,
        "linearVsValue": bound.summarize(difference.reshape(4, 4, -1).mean(-1)),
        "maximumImpliedGain": bound.summarize(maximum),
        "boundRepeated": max(headroom["mean"], headroom["bounds"][1]) < 0.0005,
        "pass": all(s["pass"] for s in models.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--proofs", type=Path, nargs=2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.output:
        prepare(args.output)
    else:
        b.decoder.print_report(
            run(args.proofs or [ROOT / f"rtm-autoresearch-864-{m}.json.gz" for m in panel.policy.MODELS], data())
        )
