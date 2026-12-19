"""R1254. Attribute signed-check gains to immediate and subsequent requests."""

import numpy as np
import rtm_trust_windows as trial
import torch

b, digest, choice, plan = trial.b, trial.digest, trial.choice, trial.plan
LOCK = "09be007b6bdc04fd090a9c9d42428786109bcb487ebd8f603b14570d2ef3d870"


def measures(z, y, phase):
    p = z[..., 1].sum(-1)
    c, f = np.moveaxis(z[..., 1:3, :].sum(-1), -1, 0)
    r = np.divide(c, c + f, out=np.full_like(c, 0.5), where=c + f > 0)
    return (p - y) ** 2, (r - (phase == 1)) ** 2


def compare_all(gain):
    # Score all paired comparisons with the same bootstrap samples as R1207.
    group = gain.reshape(len(gain), 64, -1).mean(2)
    rng = np.random.default_rng(120101)
    selections = rng.integers(0, 64, (10000, 64))
    counts = np.zeros((10000, 64))
    np.add.at(counts, (np.arange(10000)[:, None], selections), 1.0 / 64)
    draws = counts @ group.T
    family = gain.reshape(len(gain), 2, 4, -1).mean((1, 3))
    means = group.mean(1)
    for i, draw in enumerate(draws.T):
        bounds = np.quantile(draw[:, None] - draws, [0.025, 0.975], axis=0)
        gap = means[i] - means
        fb = family[i] - family
        ok = (gap >= 0.0005) & (bounds[0] > 0) & (fb.min(1) >= 0)
        yield [
            {
                "gain": float(v),
                "ci": bounds[:, j].tolist(),
                "families": fb[j].tolist(),
                "pass": bool(ok[j]),
            }
            for j, v in enumerate(gap)
        ]


def report():
    doc = b.fresh.read(choice.PATH)
    paths = b.fresh.read(trial.PATH)
    raw = b.fresh.read(trial.signed.PATH)
    original = b.fresh.read(plan.PATH)
    assert digest(doc) == paths["choices"] == trial.signed.LOCK
    assert digest(paths) == LOCK and digest(raw) == paths["observations"] == trial.LOCK
    assert digest(original) == doc["source"]
    trial.verify(doc, raw, paths["entries"], original)
    _, y, phase = plan.age.controls()["pairs"]
    y, phase = y.reshape(128, 64), phase.reshape(128, 64)
    active = np.isin(phase, [1, 2])
    ref = np.array([v["active"]["joint"] for v in original["paths"]])
    baseline, cause = measures(ref, y, phase)
    post = np.array([v["post"] for v in paths["entries"]])
    loss, q = measures(post, y[:, None, :], phase[:, None, :])
    masks = np.array([v["masks"] for v in paths["entries"]])
    assert masks.shape == (128, 4, 8, 64)
    steps = np.array([v["steps"] for v in doc["entries"]])
    changed = np.array([v["changed"] for v in paths["entries"]])
    for i in range(128):
        np.testing.assert_array_equal(masks[i], trial.masks(steps[i], changed[i]))
    diff = (baseline[:, None, :] - loss)[:, None, :, :] * masks
    reason = (cause[:, None, :] - q)[:, None, :, :] * masks
    intervals = np.stack(
        [masks[:, 1], masks[:, 2] & ~masks[:, 1], masks[:, 0] & ~masks[:, 2]], 1
    )
    levels = diff.mean(-1)
    upper = {
        "fixed": float(levels[:, 0].mean(0).max()),
        "position": float(levels[:, 0].max(1).mean()),
        "positionAndMode": float(levels.max((1, 2)).mean()),
        "allowSkip": float(np.maximum(0, levels.max((1, 2))).mean()),
    }
    assert (
        upper["fixed"] <= upper["position"] + 1e-12
        and upper["position"] <= upper["positionAndMode"] + 1e-12
    )
    policy = {
        k: np.eye(8)[[v["pick"][k] for v in doc["entries"]]]
        for k in doc["entries"][0]["pick"]
    }
    policy["uniform"] = np.full((128, 8), 1 / 8)
    gains = {"off": np.zeros_like(baseline)}
    rows = {}
    for k, weights in policy.items():
        for j, mode in enumerate(trial.MODES):
            name = k + "_" + mode
            g = np.einsum("ij,ijt->it", weights, diff[:, j])
            gains[name] = g
            r = np.einsum("ij,ijt->it", weights, reason[:, j])
            times = np.einsum("ij,ijt,iajt->a", weights, diff[:, j], intervals) / g.size
            assert abs(times.sum() - g.mean()) < 1e-12
            rows[name] = {
                "gain": float(g.mean()),
                "windows": times.tolist(),
                "checksChanged": float((weights * changed).sum()),
                "cause": float(r[active].mean()),
                "fault": float(g[phase == 2].mean()),
                "returned": float(g[phase >= 3].mean()),
            }
    stack = np.stack(list(gains.values()))
    for k, stats in zip(gains, compare_all(stack), strict=True):
        if k == "off":
            continue
        vs = {j: v for j, v in zip(gains, stats, strict=True) if j != k}
        prior = choice.old.study.compare(gains[k], True)
        np.testing.assert_allclose(vs["off"]["ci"], prior["ci"], rtol=0, atol=1e-12)
        row = rows[k]
        row["best"] = min(vs, key=lambda n: vs[n]["gain"])
        row["comparisons"] = (
            vs if k == "conflict_persist" else {n: vs[n] for n in ("off", row["best"])}
        )
        row["pass"] = (
            all(v["pass"] for v in vs.values())
            and min(row[n] for n in ("cause", "fault", "returned")) >= 0
        )
    return {
        "run": 1254,
        "source": LOCK,
        "pairs": 64,
        "newTargets": 0,
        "base": float(baseline.mean()),
        "changes": int(changed.sum()),
        "upper": upper,
        "arms": rows,
        "primary": "conflict_persist",
        "pass": rows["conflict_persist"]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
