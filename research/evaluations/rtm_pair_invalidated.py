"""R865. Does changing rejected hypothesis content affect a corrected forecast?"""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_anchored as anchor
import rtm_pair_confirm_trial as trial
import torch

b, ROOT = trial.b, trial.ROOT


def swap(x):
    # The inspected flag is false. Only bit-one states of the pre-check law may change.
    assert x.shape[-1] == 16 and np.all(x[..., [10, 11, 14, 15]] == 0)
    result = x.copy()
    result[..., [2, 3, 6, 7]] = x[..., [3, 2, 7, 6]]
    np.testing.assert_array_equal(result.reshape(-1, 8, 2).sum(-1), x.reshape(-1, 8, 2).sum(-1))
    np.testing.assert_array_equal(result[..., 8:], x[..., 8:])
    post = result[..., :8].copy()
    post[..., [2, 3, 6, 7]] = 0
    np.testing.assert_allclose(0.5 * post / post.sum(-1, keepdims=True), result[..., 8:], rtol=0, atol=1e-12)
    return result


def data():
    old = b.fresh.read(ROOT / "rtm-autoresearch-840-inputs.json.gz")["sets"]
    ref = b.fresh.read(ROOT / "rtm-autoresearch-840-olmo-1b.json.gz")
    assert trial.digest(old) == ref["inputs"]
    s, _ = trial.published()
    assert trial.trial.frozen() == s["batch"]["frozen"]
    inputs = []
    refs = {name: [] for name in trial.trial.MODELS}
    report = json.loads((ROOT / "rtm-autoresearch-843-anchored.json").read_bytes())
    for version, rows in ((843, old[4:]), (848, s["batch"]["sets"])):
        mask = ~anchor.origins(rows)
        assert mask.sum() == 512
        x = np.array([d["x"] for d in rows]).reshape(1024, 16)
        inputs.append(x[mask])
        for name, saved in refs.items():
            if version == 843:
                path = ROOT / f"rtm-autoresearch-843-{name}.json.gz"
                assert b.decoder.sha256_file(path) == next(
                    r["sha256"] for r in report["results"] if r["model"] == name
                )
                proof = b.fresh.read(path)
            else:
                proof = s["models"][name]
            saved.append(np.array(proof["predictions"]["anchored"])[mask])
    x = np.concatenate(inputs)
    alt = swap(x)
    np.testing.assert_array_equal(swap(alt), x)
    return {"original": x.tolist(), "changed": alt.tolist(), "frozen": s["batch"]["frozen"]}, {
        k: np.concatenate(v) for k, v in refs.items()
    }


def prepare(path):
    batch, _ = data()
    b.fresh.write(path, batch)
    print(trial.digest(batch))


def metrics(original, changed):
    assert original.shape == changed.shape == (512,)
    diff = np.abs(original - changed)
    return {
        "meanAbs": float(diff.mean()),
        "maxAbs": float(diff.max()),
        "aboveTolerance": int((diff > 1e-6).sum()),
        "abovePoint01": int((diff > 0.01).sum()),
        "flips": int(((original > 0.5) != (changed > 0.5)).sum()),
    }


def references(batch):
    direct = anchor.control.train
    bilinear = json.loads((ROOT / "rtm-autoresearch-841-bilinear.json").read_bytes())["matrix"]
    linear = [r["matrices"]["direct"] for r in batch["frozen"].values()]
    assert linear[0] == linear[1]

    def predict(key):
        m, d = direct.tensors([{"x": batch[key]}], "cpu")
        return {
            "direct": direct.direct(m, d, torch.zeros(8, 8)).numpy(),
            "linear": direct.direct(m, d, torch.tensor(linear[0])).numpy(),
            "bilinear": anchor.control.direct(m, d, torch.tensor(bilinear)).numpy(),
        }

    return predict("original"), predict("changed")


def run(paths):
    return score(paths, *data(), 865)


def score(paths, batch, refs, version):
    assert batch == b.fresh.read(ROOT / f"rtm-autoresearch-{version}-inputs.json.gz")
    original, changed = references(batch)
    checks = {}
    for path in paths:
        proof = b.fresh.read(path)
        name = proof["model"]
        assert name not in checks
        assert proof["input"] == trial.digest(batch) and proof["run"] == 865 and name in refs
        clean = sum(v["cases"] for v in proof["ordinary"].values()) == 612 and all(
            v["maxLogitDelta"] == 0 for v in proof["ordinary"].values()
        )
        a, c, r = [np.array(proof[k]) for k in ("original", "changed", "restored")]
        for z in (a, c, r):
            assert z.shape == (3, 1024) and np.isfinite(z).all()
            p = 1 / (1 + np.exp(-z[:2]))
            np.testing.assert_allclose(np.clip(original["direct"] + p[0] - p[1], 0, 1), z[2], rtol=0, atol=3e-7)
        restoration = float(np.max(np.abs(a - r)))
        replay = float(np.max(np.abs(a[2] - refs[name])))
        checks[name] = {
            "sha256": b.decoder.sha256_file(path),
            "ordinary": clean,
            "restoration": restoration,
            "replay": replay,
        }
        original[name] = a[2]
        changed[name] = c[2]
    assert tuple(sorted(checks)) == trial.trial.MODELS
    results = {
        cohort: {k: metrics(v[sl], changed[k][sl]) for k, v in original.items()}
        for cohort, sl in (("843", slice(512)), ("848", slice(512, None)))
    }
    passed = {k: all(r[k]["aboveTolerance"] == 0 for r in results.values()) for k in original}
    valid = all(c["ordinary"] and max(c["restoration"], c["replay"]) <= 1e-6 for c in checks.values())
    return {
        "run": version,
        "newTargets": 0,
        "heldTargets": 1024,
        "inputDigest": trial.digest(batch),
        "checks": checks,
        "valid": valid,
        "invariant": passed,
        "panels": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    p.add_argument("--proofs", nargs=2, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.output:
        prepare(args.output)
    else:
        b.decoder.print_report(
            run(args.proofs or [ROOT / f"rtm-autoresearch-865-{name}.json.gz" for name in trial.trial.MODELS])
        )
