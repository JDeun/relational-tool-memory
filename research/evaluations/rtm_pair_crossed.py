"""R862. Cross one or all training assignments with fixed and exhaustive evaluation."""

import json

import numpy as np
import rtm_pair_balanced as panel
import torch

ROOT, b, policy = panel.ROOT, panel.b, panel.policy


def single(x):
    assert x.shape[:3] == (8, 32, 8)
    i = np.arange(8)[:, None]
    g = np.arange(32)[None, :]
    assignment = 2 * ((g + i) % 4) + (g // 4 + i) % 2
    np.testing.assert_array_equal(np.sort(assignment.reshape(-1, 8), axis=-1), np.tile(np.arange(8), (32, 1)))
    return x[i, g, assignment]


def ridge(train, y, test, penalty):
    x = train.reshape(-1, train.shape[-1])
    mu, std = x.mean(0), x.std(0)
    std[std < 1e-10] = 1
    z = (x - mu) / std
    y = y.reshape(-1, 1)
    coef = np.linalg.solve(z.T @ z + penalty * np.eye(x.shape[1]), z.T @ (y - y.mean(0)))
    return (y.mean(0) + ((test - mu) / std) @ coef)[..., 0]


def scores(x, target, mode):
    train, labels, penalty = x[:4], target[:4], 1
    if mode == "one":
        train, labels = single(x)[:4], single(target)[:4]
    elif mode == "scaled":
        penalty = 8
    else:
        assert mode == "all"
    return ridge(train, labels, x[4:], penalty)


def fixed(z):
    # Assignment pattern repeats at cohort index 4.
    return single(np.concatenate([z, z], axis=0))[4:]


def assess(z, base, full):
    result = {}
    for key, marginal, initial, final in (
        ("fixed", policy.allocate(fixed(z)), fixed(base), fixed(full)),
        ("balanced", panel.allocation(z), base, full),
    ):
        loss = initial + marginal * (final - initial)
        result[key] = loss.reshape(4, 4, -1).mean(-1)
    return result


def contrast(a, c):
    dif = a - c
    return {"gain": float(dif.mean()), "bounds": policy.audit.bootstrap(dif)}


def report():
    raw, (base, full), _ = panel.samples()
    x = raw[1]
    target = base - full
    prev = json.loads((ROOT / "rtm-autoresearch-859-recheck.json").read_bytes())
    curr = json.loads((ROOT / "rtm-autoresearch-860-balanced.json").read_bytes())
    assert panel.source.study.digest(panel.rows(raw)) == curr["inputDigest"]
    features = {"linear": x, "quadratic": panel.fit.lm.quadratic(x)}
    references = {}
    for name in policy.MODELS:
        paths = [ROOT / f"rtm-autoresearch-{v}-{name}.json.gz" for v in (859, 860)]
        for p, d in zip(paths, (prev, curr), strict=True):
            assert b.decoder.sha256_file(p) == d["models"][name]["sha256"]
        prior = panel.fit.states(b.fresh.read(paths[0]), (8, 32, 16))
        states = panel.fit.states(b.fresh.read(paths[1]), raw.shape)
        for k in ("aligned", "random"):
            np.testing.assert_array_equal(single(states[k][1]), prior[k])
        features[name] = states["aligned"][1]
        features[name + "Random"] = states["random"][1]
        references[name] = ("internal", name)
        references[name + "Random"] = ("random", name)
    direct = policy.direct_scores(x[4:])

    def measure(z):
        return assess(z, base[4:], full[4:])

    controls = {k: measure(z) for k, z in direct.items()}
    controls["removed"] = controls["uniform"]
    controls["none"] = {
        "fixed": fixed(base[4:]).reshape(4, 4, -1).mean(-1),
        "balanced": base[4:].reshape(4, 4, -1).mean(-1),
    }

    def verify(k, a, d):
        ref, model = references.get(k, (k, policy.MODELS[0]))
        expected = d["models"][model]["brier"][ref]
        assert abs(float(a.mean()) - expected) < 1e-12

    for k, c in controls.items():
        verify(k, c["fixed"], prev)
        verify(k, c["balanced"], curr)
    value = controls["value"]
    result = {}
    for k, f in features.items():
        table = {mode: measure(scores(f, target, mode)) for mode in ("one", "all", "scaled")}
        verify(k, table["one"]["fixed"], prev)
        verify(k, table["all"]["balanced"], curr)
        result[k] = {
            "brier": {m: {e: float(z.mean()) for e, z in r.items()} for m, r in table.items()},
            "trainingGain": {e: contrast(table["one"][e], table["all"][e]) for e in value},
            "evaluationChange": {
                m: contrast(value["balanced"] - r["balanced"], value["fixed"] - r["fixed"]) for m, r in table.items()
            },
            "gainVsValue": {m: {e: float((value[e] - z).mean()) for e, z in r.items()} for m, r in table.items()},
        }
    return {
        "run": 862,
        "heldTargets": 896,
        "newTargets": 0,
        "matchedProjections": True,
        "controls": {k: {e: float(v.mean()) for e, v in c.items()} for k, c in controls.items()},
        "results": result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
