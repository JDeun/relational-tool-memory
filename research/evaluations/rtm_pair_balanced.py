"""R860. Integrate over all assignments of paired histories and inspection positions."""

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import rtm_pair_recheck as policy
import torch

b, ROOT, source, fit = policy.b, policy.ROOT, policy.source, policy.fit
ASSIGN = np.array(list(permutations(range(8))), dtype=np.int8)


def design(x, flags):
    # (environment, history, time, position, pre/post, sixteen masses).
    snapshots = source.update.encode(x[:, :, :2], flags[:, :, None, :])
    return snapshots[..., 8:].transpose(4, 0, 1, 3, 2, 5).reshape(2, 32, 8, 16)


def samples(*, with_value=False):
    values = []
    raw = []
    labels = []
    novel = []
    for v, x, y, unseen, flags, _ in source.datasets():
        raw.append(design(x, flags))
        post = source.update.encode(x, flags[:, :, None, :])[..., 1, :]
        r, off, on, _ = policy.temporal.trust.decode(post)
        variance = r * (1 - r) * (on - off) ** 2
        values.append(variance[:, :, 1:].mean(2).reshape(32, 8))
        base = off + r * (on - off)
        full = np.where(flags[:, :, None, ::-1], on, off)
        assert full.shape == base.shape == (32, 4, 8, 2)
        if v in source.update.TEST:
            sealed = source.update.read(v)["sealed"]
            pred = sealed["predictions"]
            np.testing.assert_allclose(base, pred["checked"], atol=1e-10, rtol=0)
            np.testing.assert_allclose(full, np.repeat(np.asarray(pred["both"])[..., None], 2, -1), atol=1e-10, rtol=0)
        loss = np.stack([((a - y[:, None, :, None]) ** 2)[:, :, 1:, :].mean(2).reshape(32, 8) for a in (base, full)])
        labels.append(loss)
        novel.append(unseen)
    raw = np.stack(raw, axis=1)
    assert raw.shape == (2, 8, 32, 8, 16)
    data = policy.read_data()
    for i, (matrix, s) in enumerate(zip(raw[1], data, strict=True)):
        g = np.arange(32)
        chosen = 2 * ((g + i) % 4) + (g // 4 + i) % 2
        np.testing.assert_allclose(matrix[g, chosen], policy.encode(np.asarray([s["x"]]))[0], atol=1e-12, rtol=0)
    panel = raw, np.stack(labels, axis=1), np.stack(novel)
    return (*panel, np.stack(values)) if with_value else panel


def rows(x):
    return [[0, v, 0.5] for v in x.reshape(-1, 16).tolist()]


def prepare(path):
    inputs = rows(samples()[0])
    b.fresh.write(path, {"rows": inputs})
    print(len(inputs), source.study.digest(inputs))


def top_two(z):
    z = np.asarray(z, dtype=np.float64)
    cut = np.partition(z, 6, axis=-1)[..., 6:7]
    tied = np.abs(z - cut) <= 1e-12
    higher = (z > cut) & ~tied
    w = higher + tied * ((2 - higher.sum(-1, keepdims=True)) / tied.sum(-1, keepdims=True))
    np.testing.assert_allclose(w.sum(-1), 2, rtol=0, atol=1e-12)
    return w


SLOTS = np.arange(8)
CELLS = (8 * SLOTS + ASSIGN).ravel()


def conditional(scores):
    # Marginal selection probability given the history of this slot. Each of the
    # eight conditions occurs exactly 7! times here, once per permutation of the rest.
    assert scores.shape == (8, 8) and np.isfinite(scores).all()
    weights = top_two(scores[SLOTS, ASSIGN])
    prob = np.bincount(CELLS, weights=weights.ravel(), minlength=64).reshape(8, 8) * (8 / len(ASSIGN))
    np.testing.assert_allclose(prob.sum() / 8, 2, atol=1e-12, rtol=0)
    assert prob.min() >= 0 and prob.max() <= 1 + 1e-12
    return np.clip(prob, 0, 1)


def allocation(scores):
    assert scores.shape == (4, 32, 8)
    return np.stack([conditional(z) for z in scores.reshape(-1, 8, 8)]).reshape(scores.shape)


def score_table(raw, states, target):
    assert target.shape == (4, 32, 8, 1)
    x = raw[1]
    scores = policy.direct_scores(x[4:])
    features = {
        "linear": x,
        "quadratic": fit.lm.quadratic(x),
        "internal": states["aligned"][1],
        "pre": states["aligned"][0],
        "random": states["random"][1],
    }
    for name, f in features.items():
        scores[name] = fit.utility.internal.ridge(f[:4], target, f[4:])[..., 0]
        if name == "internal":
            scores["removed"] = fit.utility.internal.ridge(f[:4], target, np.zeros_like(f[4:]))[..., 0]
    return scores


def evaluate(scores, base, full, novel, clean, removed="uniform"):
    probs = {k: allocation(z) for k, z in scores.items()}
    np.testing.assert_array_equal(probs["removed"], probs[removed])
    stats = policy.evaluate(probs, base[..., None], full[..., None], novel, clean)
    assert abs(stats["brier"]["uniform"] - (0.75 * base.mean() + 0.25 * full.mean())) < 1e-12
    return stats


def run(paths):
    raw, losses, novel = samples()
    inputs = rows(raw)
    assert inputs == b.fresh.read(ROOT / "rtm-autoresearch-860-inputs.json.gz")["rows"]
    base, full = losses
    target = (base[:4] - full[:4])[..., None]
    models = {}
    common = {}
    for path in paths:
        proof = b.fresh.read(path)
        name = proof["model"]
        ref = b.fresh.read(ROOT / f"rtm-autoresearch-859-{name}.json.gz")
        assert name in policy.MODELS and proof["input"] == source.study.digest(inputs)
        assert all(proof[k] == ref[k] for k in ("bridge", "report", "public", "geometry", "calibration"))
        clean = sum(v["cases"] for v in proof["ordinary"].values()) == 612 and all(
            v["maxLogitDelta"] == 0 for v in proof["ordinary"].values()
        )
        states = fit.states(proof, raw.shape)
        scores = score_table(raw, states, target)
        for k in ("value", "uniform", "linear", "quadratic", "crossing", "uncertainty"):
            if k in common:
                np.testing.assert_array_equal(scores[k], common[k])
            common[k] = scores[k]
        models[name] = evaluate(scores, base[4:], full[4:], novel[4:], clean) | {"sha256": b.decoder.sha256_file(path)}
    assert tuple(sorted(models)) == policy.MODELS
    return {
        "run": 860,
        "inputDigest": source.study.digest(inputs),
        "newTargets": 0,
        "heldTargets": 896,
        "checks": 32,
        "assignmentsPerBlock": len(ASSIGN),
        "models": models,
        "pass": all(s["pass"] for s in models.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    p.add_argument("--proofs", type=Path, nargs=2)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.output:
        prepare(args.output)
    else:
        b.decoder.print_report(
            run(args.proofs or [ROOT / f"rtm-autoresearch-860-{name}.json.gz" for name in policy.MODELS])
        )
