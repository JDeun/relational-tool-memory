"""R1068. Limit prediction movement toward prior evidence within the same request."""

import argparse
import json

import numpy as np
import rtm_aligned_trust as trust
import torch

b, root, direct, aligned = trust.b, trust.root, trust.direct, trust.aligned
MODELS = trust.MODELS
PATH = root / "rtm-autoresearch-1068-forecasts.json.gz"


def move(u, p, r, reverse=False):
    end = (2 * p - u).clip(0, 1) if reverse else u
    return np.clip(r, np.minimum(end, p), np.maximum(end, p))


def policy(u, p, r):
    out = {}
    for label, reverse in (("memory", False), ("observation", True)):
        v = move(u, p, r, reverse)
        np.testing.assert_allclose(
            move(1 - u, 1 - p, 1 - r, reverse), 1 - v, atol=1e-12, rtol=0
        )
        np.testing.assert_array_equal(move(p, p, r, reverse), p)
        np.testing.assert_array_equal(move(u, p, p, reverse), p)
        np.testing.assert_array_equal(v[..., 0], p[..., 0])
        out[label] = v
    return out


def prepare():
    data, controls = aligned.verify()
    summary = json.loads(trust.REPORT.read_bytes())
    assert summary["inputs"] == aligned.INPUT and summary["controls"] == aligned.PRED
    held = data["sets"][4:]
    assert all(set(row) == {"x", "version", "before"} for row in held)
    joint, u = [
        np.asarray([v[k] for v in held]).reshape(3, 128, 64, 3, 2)
        for k in ("x", "before")
    ]
    p = controls["removed"]
    np.testing.assert_array_equal(joint[..., 1].sum(-1), p)
    np.testing.assert_allclose(u.sum((-2, -1)), 1, atol=1e-12, rtol=0)
    u = u[..., 1].sum(-1).clip(0, 1)
    u[..., 0] = p[..., 0]
    extra = {"prior": u, "halfPrior": (u + p) / 2}
    for name in ("alignedLinear", "alignedBilinear"):
        extra.update(
            {name + "_" + k: v for k, v in policy(u, p, controls[name]).items()}
        )
    models = {}
    for m in MODELS:
        path = trust.file(983, m)
        assert b.decoder.sha256_file(path) == summary["models"][m]["sha256"]
        expected = b.fresh.read(trust.file(903, m))["report"]
        s, valid, _ = trust.study.engine.validate(
            b.fresh.read(path), m, expected, run=983
        )
        assert valid
        r = direct.forecast(joint, s)
        outputs = policy(u, p, r)
        models[m] = {k: v.tolist() for k, v in outputs.items()}
    return {
        "run": 1068,
        "source": b.decoder.sha256_file(trust.REPORT),
        "controls": {k: v.tolist() for k, v in extra.items()},
        "models": models,
    }


def report():
    record = b.fresh.read(PATH)
    assert record == prepare()
    _, x, old, t, y, phase, _ = trust.inputs()
    novel = direct.load()[-1]
    p = x[..., 0]
    shared = {k: v for k, v in old.items() if not k.startswith("adjacent_")}
    shared.update({k: np.array(v) for k, v in record["controls"].items()})
    stable = (phase == 0).all(-1)
    assert (stable.sum(1) == 64).all()
    models = {}
    for i, m in enumerate(MODELS, 1):
        memory, observation = [
            np.array(record["models"][m][k]) for k in ("memory", "observation")
        ]
        r = x[..., i]
        candidates = shared | {
            "adjacentInternal": old["adjacent_" + m],
            "alignedInternal": r,
            "observation": observation,
        }
        extra = {k: ((v - y) ** 2).mean((1, 2)) for k, v in candidates.items()}
        result = direct.compare(memory, p, y, t, phase, novel, extra)
        gain = (r - y) ** 2 - (memory - y) ** 2
        models[m] = result | {
            "stableVsUnbounded": [
                float(g[s].mean()) for g, s in zip(gain, stable, strict=True)
            ],
            "towardPrior": int((np.abs(memory - p) > 1e-12).sum()),
            "towardObservation": int((np.abs(observation - p) > 1e-12).sum()),
        }
    return {
        "run": 1068,
        "forecasts": direct.trial.digest(record),
        "heldTargets": 24576,
        "newTargets": 0,
        "models": models,
        "pass": all(r["pass"] for r in models.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    if parser.parse_args().lock:
        assert not PATH.exists()
        record = prepare()
        b.fresh.write(PATH, record)
        print(direct.trial.digest(record))
    else:
        b.decoder.print_report(report())
