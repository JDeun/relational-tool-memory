"""R791. Test whether inserted memory improves language-conditioned provenance decisions."""

import argparse
from pathlib import Path

import numpy as np
import rtm_notice_inference as infer
import rtm_source_cue as cue
import torch

from rtm_model.revision_evidence import digest

ROOT, b = infer.ROOT, cue.b
RUNS = tuple(infer.NOTES)
SHAPE = (32, 2, 8, 2)


def quadratic(x):
    i, j = np.triu_indices(x.shape[-1])
    return np.concatenate([x, x[..., i] * x[..., j]], axis=-1)


def flatten(x):
    return x.reshape(-1, x.shape[-1])


def fit(features, d, target, weight):
    x = flatten(features)
    w = weight.ravel()
    mu = np.average(x, axis=0, weights=w)
    std = np.sqrt(np.average((x - mu) ** 2, axis=0, weights=w))
    std[std < 1e-10] = 1
    design = np.column_stack([np.ones(len(x)), (x - mu) / std]) * d.reshape(-1, 1)
    coef = np.linalg.solve(design.T @ (w[:, None] * design) + np.eye(design.shape[1]), design.T @ (w * target.ravel()))
    assert np.isfinite(coef).all()
    return mu, std, coef


def adjust(params, features, r):
    mu, std, coef = params
    return np.clip(r + coef[0] + ((features - mu) / std) @ coef[1:], 0, 1)


def base_data(sources):
    x = np.stack([v[1][:, :, :8, :] for v in sources])
    y = np.stack([v[2][:, :8] for v in sources])
    novel = np.stack([v[3].reshape(32, 64)[:, :8] for v in sources])
    a, c, d, r = [np.repeat(z[..., None], 2, axis=-1) for z in np.moveaxis(x, -1, 0)]
    assert a.shape == (3, *SHAPE)
    np.testing.assert_allclose(c + r * (a - c), d, rtol=0, atol=1e-10)
    return a, c, r, y, novel


def raw_rows(rows, a, c, r):
    raw = np.array([row[2][:12] for row in rows]).reshape(3, *SHAPE, 12)
    joint = raw.reshape(3, *SHAPE, 2, 3, 2).sum(-2)
    reference = np.stack([r * (1 - a), r * a, (1 - r) * (1 - c), (1 - r) * c], axis=-1)
    np.testing.assert_allclose(joint.reshape(reference.shape), reference, rtol=0, atol=1e-10)
    return raw


def language(values, train, test):
    logit = values[..., 0]
    pos, neg = logit[train].mean(axis=(0, 1, 2, 3))
    if abs(pos - neg) < 1e-10:
        return np.full_like(logit[test], 0.5)
    return np.clip(0.1 + 0.8 * (logit[test] - neg) / (pos - neg), 0.1, 0.9)


def predictions(a, c, r, y, raw, on, off, test):
    train = np.arange(3) != test
    diff = a - c
    direct = c + r * diff
    w = np.broadcast_to(np.array([[0.9, 0.1], [0.1, 0.9]])[:, None, :], r[train].shape)
    target = y[train, :, None, :, None] - direct[train]
    p = language(off, train, test)
    r0 = r[test]
    result = {"ignore": r0, "language": cue.update(r0, p), "parsed": cue.update(r0, np.array([0.9, 0.1]))}
    width = {}
    external = np.concatenate([off, raw], axis=-1)
    for key, features in (("internal", on), ("linear", external), ("quadratic", quadratic(external))):
        params = fit(features[train], diff[train], target, w)
        width[key] = len(params[2])
        result[key] = adjust(params, features[test], r0)
        if key == "internal":
            result["off"] = adjust(params, off[test], r0)
    return {k: c[test] + v * diff[test] for k, v in result.items()}, width


def evaluate(sources, rows, file):
    proof = infer.fresh.read(file)
    name = proof["model"]
    assert name in infer.MODELS and proof["input"] == digest(rows)
    ref = infer.fresh.read(ROOT / f"rtm-autoresearch-751-{name}.json.gz")
    assert proof["bridge"] == infer.fresh.BRIDGES[674][name][1]
    assert all(proof[k] == ref[k] for k in ("bridge", "report", "public"))
    assert proof["basis"] == digest(ref["calibration"])
    ordinary = proof["ordinary"].values()
    clean = sum(v["cases"] for v in ordinary) == 612 and all(v["maxLogitDelta"] == 0 for v in ordinary)
    on, off = [np.asarray(proof[k]).reshape(3, *SHAPE, 17) for k in ("on", "off")]
    assert np.isfinite(on).all() and np.isfinite(off).all()
    a, c, r, y, novel = base_data(sources)
    raw = raw_rows(rows, a, c, r)
    results = {}
    for i, run in enumerate(RUNS):
        values, width = predictions(a, c, r, y, raw, on, off, i)
        losses = {k: (v - y[i, :, None, :, None]) ** 2 for k, v in values.items()}
        row = {}
        for q in (0.9, 0.5, 0.1):
            errors = {k: cue.average(v, q) for k, v in losses.items()}
            row[str(q)] = {
                "brier": {k: float(v.mean()) for k, v in errors.items()},
                "comparisons": {
                    k: cue.comparison(v - errors["internal"], novel[i]) for k, v in errors.items() if k != "internal"
                },
            }
            reference = cue.assessment(sources[i][1][:, :, :8], y[i], novel[i])
            assert abs(reference[str(q)]["adjusted"] - row[str(q)]["brier"]["parsed"]) < 1e-10
        row["pass"] = (
            all(s["pass"] for s in row["0.9"]["comparisons"].values())
            and row["0.5"]["comparisons"]["ignore"]["gain"] >= -0.0005
        )
        row["noticeRanking"] = float((off[i, ..., 0, 0] > off[i, ..., 1, 0]).mean())
        results[str(run)] = row
    return {
        "model": name,
        "readoutWidths": width,
        "cohorts": results,
        "ordinaryPreserved": clean,
        "advance": clean and all(v["pass"] for v in results.values()),
        "sha256": infer.hidden.sha256_file(file),
    }


def audit(sources, files):
    rows = infer.inputs()
    items = [evaluate(sources, rows, f) for f in files]
    assert sorted(x["model"] for x in items) == sorted(infer.MODELS)
    return {
        "run": 791,
        "newTargets": 0,
        "earlyTargets": 768,
        "combinations": len(rows),
        "input": digest(rows),
        "results": items,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs=2, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    b.decoder.print_report(audit(list(cue.symmetric.cohorts()), args.files))
