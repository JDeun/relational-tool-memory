"""R5603. Separate irreducible noise, collisions and readout error on new laws."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_cross_match as cross
import rtm_carry_online_budget_confirmation_validity_input as source
import rtm_carry_online_budget_confirmation_validity_read as run
import torch

from research.runtime import rtm_validity_score as score
from research.runtime.rtm_wide_interaction import controls

ROOT = source.ROOT
DEST = ROOT / "rtm-autoresearch-5603-confirmation-validity.json"
READS = {
    "qwen": "aa339f849c5bb01e38e3554eb0338ea0e5edaa8a4ea0ccfac012790c39c6390a",
    "gemma": "0e297c59e42a8ecb6bdd034d9c42c601a3e5014ed489f07f6c80dab2aab2317a",
}
NAMES = (*run.read.KINDS, "raw", "outer", "old", "relation")
EXPECTED = ("initial", "added", "corrupted", "restored")


def verify(name, meta, spec, weights):
    assert meta["run"] == spec.run_id and meta["backbone"] == name
    assert meta["revision"] == cross.REV[name] and meta["source"] == spec.source
    assert meta["registration"] == run.REG and meta["weights"] == weights
    assert meta["ordinary"] == [6, 0] and meta["rows"] == 768
    assert meta["kinds"] == list(run.read.KINDS)
    assert len(meta["errors"]) == len(meta["digests"]) == 5
    scale = np.array(meta["scale"])
    np.testing.assert_allclose(scale, spec.scales, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        scale * meta["rms"][1:], meta["rms"][0], atol=1e-12, rtol=1e-12
    )
    for err in meta["errors"]:
        assert max(err.values()) < 1e-8 and err["maxOff"] < 1e-10
        if name == "gemma":
            assert max(scale[:3]) * err["maxOff"] < 1e-10
            assert (
                max(scale[i] * err[n] for i, n in enumerate(run.read.KINDS[:3])) < 1e-8
            )


def reshape(x):
    # Three rotations, then the input generator's condition, stage, world order.
    if x.shape[:2] != (3, 256) or x.dtype != np.float64:
        raise ValueError("Unaligned record grid")
    return x.reshape(3, 4, 4, 16, -1).transpose(1, 2, 0, 3, 4)


def raw_features(rows):
    old, relation = rows[:, :, 0], rows[:, :, 1]
    outer = (old[..., None] * relation[..., None, :]).reshape(3, 256, 64)
    return [rows.reshape(3, 256, 16), outer, old, relation]


def trials(name):
    import rtm_carry_online_adapter as model

    spec = run.Validity(name)
    rows, ws, weights, _, _ = spec.inputs(source.DEST)
    path = ROOT / f"{spec.tag}.json"
    assert run.read.sha(path) == READS[name]
    meta = json.loads(path.read_text())
    verify(name, meta, spec, weights)
    mass, proj = [
        torch.tensor(meta[k], dtype=torch.float64) for k in ("mass", "projected")
    ]
    extra = raw_features(rows.numpy())
    for i, w in enumerate(ws):
        p = ROOT / f"{spec.tag}-{i}.npz"
        assert run.read.sha(p) == meta["digests"][i]
        with np.load(p) as f:
            assert (
                int(f["run"]) == spec.run_id and str(f["revision"]) == cross.REV[name]
            )
            assert int(f["seedIndex"]) == i and str(f["weights"]) == weights[i]
            assert str(f["source"]) == spec.source and str(f["registration"]) == run.REG
            hidden, pre = f["reads"]
        writes = model.write(rows.reshape(-1, 2, 8), w)
        projected, coeff, plain = [
            v.numpy().reshape(3, 256, 16) for v in controls(writes, mass, proj)
        ]
        if name == "qwen":
            np.testing.assert_allclose(projected, pre, rtol=1e-12, atol=1e-12)
        # Train-only RMS normalization is applied in score. Keep unscaled values
        # for storage precision diagnostics, including Gemma's native pre-MLP view.
        yield [reshape(x) for x in (hidden, pre, coeff, plain, *extra)]


def evaluate(features, args):
    fits = {}
    metrics = {}
    forecasts = {}
    for name, x in zip(NAMES, features, strict=True):
        fitted = score.score(x, *args)
        p = fitted.pop("pred")
        forecasts[name] = p.tolist()
        metrics[name] = score.metrics(p, *args)
        fits[name] = fitted
    direct = source.actual(features[NAMES.index("raw")].reshape(*score.SHAPE, 2, 8))
    metrics["exact"] = score.metrics(direct, *args)
    metrics["off"] = score.metrics(fits["hidden"]["off"], *args)
    assert np.max(metrics["exact"]["excess"]) < 1e-12
    for name in ("old", "relation", "raw"):
        np.testing.assert_allclose(metrics[name]["brier"], 0.25, rtol=0, atol=1e-12)
    for name in ("old", "relation"):
        collision = np.array(fits[name]["collision"]["fp64"])
        np.testing.assert_allclose(
            collision + metrics["exact"]["brier"], 0.25, rtol=0, atol=1e-12
        )
    return {"fit": fits, "metrics": metrics, "predictions": forecasts}


def summarize(results):
    avg = {}
    for name in (*NAMES, "exact", "off"):
        rows = [d["metrics"][name] for d in results]
        avg[name] = {
            k: np.mean([row[k] for row in rows], 0).tolist()
            for k in ("brier", "excess", "flip")
        }
        for k in ("restoreError", "placeboError", "decompositionError"):
            avg[name][k] = max(r[k] for r in rows)
        if name in NAMES:
            avg[name]["collision"] = {
                fmt: np.mean(
                    [v["fit"][name]["collision"][fmt] for v in results], 0
                ).tolist()
                for fmt in ("fp64", "fp16")
            }
    return avg


def assess(avg):
    first, after = avg["hidden"]["brier"][0]
    (p0, p1), (p2, p3) = avg["hidden"]["flip"]
    checks = {
        "betterThanFirst": after < first,
        "decrease": p0 > 0.5 > p1,
        "increase": p2 < 0.5 < p3,
        "restore": avg["hidden"]["restoreError"] < 1e-8,
        "placebo": avg["hidden"]["placeboError"] < 1e-8,
    }
    checks.update(
        {
            "betterThan." + k: after < avg[k]["brier"][0][1]
            for k in ("off", "old", "relation", "write")
        }
    )
    return checks


@torch.no_grad()
def report():
    assert run.read.sha(source.DEST) == run.LOCK
    with np.load(source.DEST) as f:
        assert tuple(f["stages"]) == EXPECTED
        e, _, r, q = f["bits"]
        args = (f["mass"], f["labels"], f["target"], e, r, q)
    doc = {
        "run": 5603,
        "registration": run.REG,
        "source": run.LOCK,
        "reads": READS,
        "axes": {
            "brier": "informative or placebo, initial or added",
            "flip": "agree then conflict or conflict then agree, initial or added",
            "predictions": "law stage rotation world",
        },
    }
    for name in READS:
        results = [evaluate(views, args) for views in trials(name)]
        assert len(results) == 5
        avg = summarize(results)
        checks = assess(avg)
        doc[name] = {
            "writers": results,
            "average": avg,
            "checks": checks,
            "pass": all(checks.values()),
        }
    doc["pass"] = all(doc[k]["pass"] for k in READS)
    return doc


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    result = report()
    if not DEST.exists():
        with DEST.open("x") as fp:
            json.dump(
                result, fp, sort_keys=True, allow_nan=False, separators=(",", ":")
            )
            fp.write("\n")
    assert json.loads(DEST.read_text()) == result
    print(run.read.sha(DEST))
    print("finite", result["pass"])
