"""R1069. Move toward memory only on relative evidence for inspection failure."""

import argparse
import json

import numpy as np
import rtm_aligned_policy as policy
import torch

b, root, direct, trust = policy.b, policy.root, policy.direct, policy.trust
LOCK = "ab04bc8385e365877880ab40367f9705cc7f75dd4e2ca2a185b761445b78080f"
PATH = root / "rtm-autoresearch-1069-forecasts.json.gz"


def ratio(a, b):
    v = np.divide(a - b, a + b, out=np.zeros_like(a, dtype=float), where=a + b > 0)
    return np.where(abs(v) > 1e-12, v, 0.0)


def signal(before, now):
    c0, f0 = before[..., 1], before[..., 2]
    c, f = now[..., 1], now[..., 2]
    h = ratio(f * c0, c * f0)
    current = ratio(f, c)
    h[..., 0] = current[..., 0] = 0
    return h, current


def gate(p, h, memory, observation):
    return np.clip(p + np.abs(h) * (np.where(h > 0, memory, observation) - p), 0, 1)


def prepare():
    earlier = b.fresh.read(policy.PATH)
    assert direct.trial.digest(earlier) == LOCK
    assert earlier == policy.prepare()
    data = b.fresh.read(policy.aligned.controls.bundle)
    assert direct.trial.digest(data) == policy.aligned.INPUT
    before, now = [
        np.array([s[k] for s in data["sets"][4:]]).reshape(3, 128, 64, 3, 2)
        for k in ("before", "x")
    ]
    p = now[..., 1].sum(-1)
    a, z = before.sum(-1), now.sum(-1)
    h, current = signal(a, z)
    np.testing.assert_array_equal(signal(a[..., [0, 2, 1]], z[..., [0, 2, 1]])[0], -h)
    np.testing.assert_array_equal(signal(a, a)[0], 0)
    np.testing.assert_array_equal(gate(p, h, p, p), p)
    u = np.asarray(earlier["controls"]["prior"])
    controls = {"endpoint": gate(p, h, u, (2 * p - u).clip(0, 1))}
    for name in ("alignedLinear", "alignedBilinear"):
        m, o = [
            np.asarray(earlier["controls"][name + "_" + key])
            for key in ("memory", "observation")
        ]
        controls[name + "_gate"] = gate(p, h, m, o)
    models = {}
    for model, row in earlier["models"].items():
        m, o = [np.asarray(row[key]) for key in ("memory", "observation")]
        results = {
            k: gate(p, v, m, o)
            for k, v in (("primary", h), ("reverse", -h), ("current", current))
        }
        np.testing.assert_allclose(
            gate(1 - p, h, 1 - m, 1 - o), 1 - results["primary"], rtol=0, atol=1e-12
        )
        assert np.all(results["primary"][h == 0] == p[h == 0])
        models[model] = {k: v.tolist() for k, v in results.items()}
    return {
        "run": 1069,
        "source": LOCK,
        "models": models,
        "controls": {k: v.tolist() for k, v in controls.items()},
        "signal": {
            k: int(v.sum())
            for k, v in (("positive", h > 0), ("negative", h < 0), ("zero", h == 0))
        },
    }


def report():
    record = b.fresh.read(PATH)
    assert record == prepare()
    earlier = b.fresh.read(policy.PATH)
    _, x, old, t, y, phase, _ = trust.inputs()
    novel = direct.load()[-1]
    baseline = x[..., 0]
    prior = json.loads((root / "rtm-autoresearch-1068-policy.json").read_bytes())
    assert prior["forecasts"] == LOCK
    common = {k: v for k, v in old.items() if not k.startswith("adjacent_")}
    for data in (earlier, record):
        common.update({k: np.asarray(v) for k, v in data["controls"].items()})
    models = {}
    for i, model in enumerate(trust.MODELS, 1):
        comp = common | {
            "adjacentInternal": old["adjacent_" + model],
            "alignedInternal": x[..., i],
        }
        for data in (earlier, record):
            comp.update({k: np.asarray(v) for k, v in data["models"][model].items()})
        q = comp.pop("primary")
        extra = {k: ((v - y) ** 2).mean((1, 2)) for k, v in comp.items()}
        for j, key in enumerate(direct.phases.IDS):
            checks = prior["models"][model]["panels"][str(key)]
            assert abs(checks["brier"] - extra["memory"][j]) < 1e-12
            for k, v in checks["margins"].items():
                if k != "best908":
                    assert abs(extra[k][j] - checks["brier"] - v) < 1e-12
        result = direct.compare(q, baseline, y, t, phase, novel, extra)
        models[model] = result | {"changed": int((abs(q - baseline) > 1e-12).sum())}
    return {
        "run": 1069,
        "newTargets": 0,
        "heldTargets": int(y.size),
        "signal": record["signal"],
        "forecasts": direct.trial.digest(record),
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
