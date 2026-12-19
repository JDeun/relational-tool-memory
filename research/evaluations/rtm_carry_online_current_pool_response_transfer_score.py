"""R2873–2878. Shared bootstrap for the conditional update on four backbones."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_export as export
import rtm_carry_online_current_pool_response_panel_skip as skip
import rtm_carry_online_current_trust_frozen as earlier
import torch

prev, policy, fit, read = skip.prev, skip.policy, skip.fit, skip.read
old = prev.old
INPUT = "e2cd7f6831c0c6cb538dd8de5ecb99ee53218e50d36c9e97e881fbadf2162377"
SOURCE = "2c94b1544cf528732be5fdd6a118b320255b4b33449e28d6553e4e6a37d5e7f7"
PORTS = {
    "2B": "2870-response-2b",
    "olmo-1b": "2871-response-olmo",
    "gemma-e2b": "2872-response-gemma",
}
MODELS = ("0.8B", *PORTS)
CONTROLS = ("gatedDirect", "relationOff", "full", "none", "linearized")
LABELS = (*MODELS, *CONTROLS[:-1], *(k + "-fast" for k in MODELS))


def linear(x, w, kernel, scale):
    return np.einsum("bi,kij,bj->bk", x[:, 0] @ w[0], kernel, x[:, 1] @ w[1]) / scale


def transfer(locks):
    assert len(locks) == len(PORTS) and export.sha(export.PATH) == INPUT
    with np.load(export.PATH) as f:
        for k, v in export.prepare().items():
            np.testing.assert_array_equal(v, f[k])
        x, w = f["x"], f["w"]
    with np.load(read.PATH) as f:
        u = f["inputs"]
        use = u[:, 1, 3] == 1
        np.testing.assert_array_equal(x, u[use])
        raw = {"0.8B": f["scores"][0][use]}
    src = fit.train.old.score.test
    assert fit.model.sha(src.PATHS["0.8B"]) == src.LOCKS[0]
    with np.load(src.PATHS["0.8B"]) as f:
        raw["0.8B-fast"] = linear(x, w, f["mixed"], f["scale"])
    audit = {}
    for i, (name, label) in enumerate(PORTS.items()):
        path = fit.PATH.with_name(f"rtm-autoresearch-{label}.npz")
        assert fit.model.sha(path) == locks[i]
        assert fit.model.sha(earlier.REFERENCES[name]) == earlier.REF_HASH[i]
        with np.load(path) as f, np.load(earlier.REFERENCES[name]) as ref:
            assert tuple(f["names"]) == ("internal", "relationOff", "linearized")
            assert str(f["input"]) == INPUT and str(f["backbone"]) == name
            for k in ("mixed", "scale", "revision", "backbone"):
                np.testing.assert_array_equal(f[k], ref[k])
            assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
            assert int(f["unique"]) == len(x) and f["off_error"] < 1e-8
            np.testing.assert_array_equal(f["ordinary"], [6, 0])
            values = f["scores"]
            assert values.shape == (3, len(x), 4) and np.isfinite(values).all()
            assert not values[1].any()
            np.testing.assert_allclose(
                values[2], linear(x, w, f["mixed"], f["scale"]), atol=1e-10, rtol=0
            )
            raw[name], raw[name + "-fast"] = values[0], values[2]
            audit[name] = {
                "revision": str(f["revision"]),
                "error": float(abs(f["checks"]).max()),
                "seconds": f["seconds"].tolist(),
            }
    result = {}
    for k, v in raw.items():
        z = np.zeros((len(u), 4))
        z[use] = np.tanh(v)
        result[k] = z
    return result, audit


def forecasts(n, readouts, index, target):
    d, stops, _, live, pooled, stats = read.load(n)
    j = read.panels.archive.inputs(n)[3]
    fixed = fit.fixed().numpy()
    with np.load(fit.PATH) as f:
        theta = f["internal_theta"]
    h, p = np.indices((256, 9))
    errors = []
    out = []
    for t, stop in enumerate(stops):
        pos = h, p, stop
        chosen = j[pos]
        wrong = (d["flips"] >> chosen) & 1
        b = d["base"]
        columns, f, active = fit.train.features(
            b, d["verified"][h, p, chosen], d["steps"][h, stop], stop, wrong
        )
        _, x, _ = fit.base.prior.features(columns, b, f, stats[pos], pooled[pos])
        valid = live[pos]
        v = dict(zip(("gated", *policy.CONTROLS), target[t], strict=True))
        for k, rows in readouts.items():
            s = rows[index[pos]]
            z = s[..., 0, :] - s[..., 1, :]
            assert not z[wrong == 0].any()
            a = fit.gate(
                *(torch.from_numpy(q) for q in (x, fixed, z, theta, valid))
            ).numpy()
            v[k] = fit.prior.prediction(a, b, f)
            np.testing.assert_array_equal(v[k][~active], b[~active])
            np.testing.assert_array_equal(
                v[k][wrong == 0], v["relationOff"][wrong == 0]
            )
        np.testing.assert_allclose(v["0.8B"], v["gated"], rtol=0, atol=1e-13)
        a = np.stack([v[k] for k in LABELS])
        assert np.isfinite(a).all() and a.min() >= -1e-11 and a.max() <= 1 + 1e-11
        count, err = prev.score.trial.prefix.audit(
            np.moveaxis(a, 0, -1), d["steps"], d["flips"]
        )
        assert count > 0 and err < 1e-10
        errors.append([count, err])
        out.append(a)
    return np.stack(out), errors


def contrasts(gain):
    # R2779 returns loss differences from the first method. Rebase all pairs.
    g = np.concatenate([np.zeros_like(gain[:, :1]), gain], axis=1)
    return np.stack(
        [
            np.stack(
                [
                    g[:, LABELS.index(k + "-fast" if c == "linearized" else c)]
                    - g[:, LABELS.index(k)]
                    for c in CONTROLS
                ],
                1,
            )
            for k in MODELS
        ],
        1,
    )


def analyze(num, den, loss, ref):
    assert num.shape == (5, 2, 4, 5, 6, 256) and den.shape == (5, 6, 256)
    rows, draws, profiles = {}, [], {}
    for i, env in enumerate(("usual", "shifted")):
        idx = slice(i * 128, (i + 1) * 128)
        n = num[..., idx]
        d = den[..., idx]
        rng = np.random.default_rng(prev.SEEDS[i])
        size = prev.cohorts.DRAWS
        a = np.zeros((size, 2, 4, 5, 2))
        b = np.zeros((size, 2))
        for x, y in zip(n, d, strict=True):
            w = rng.multinomial(32, np.full(32, 1 / 32), size=(size, 4)).reshape(
                -1, 128
            )
            a += (w @ x[..., :2, :].reshape(-1, 128).T).reshape(size, 2, 4, 5, 2)
            b += w @ y[:2].T
        assert b.min() > 0 and d.sum((0, 2)).min() > 0
        boot = a / b[:, None, None, None, :]
        means = n.sum((0, 5)) / d.sum((0, 2))
        for t, name in enumerate(prev.cohorts.SCHEDULES):
            tag = f"{env}/{name}"
            avg = loss[:, t, :, idx].mean((0, 2))
            for j, k in enumerate(MODELS):
                checks = {
                    p: float(r)
                    for p, r in zip(prev.PHASES, means[t, j, 3], strict=True)
                }
                profiles[tag + "/" + k] = {"brier": float(avg[j]), "vsNone": checks}
                if j == 0:
                    assert abs(avg[j] - ref["profiles"][tag]["brier"]["gated"]) < 1e-13
                for c, control in enumerate(CONTROLS):
                    col = LABELS.index(
                        k + "-fast" if control == "linearized" else control
                    )
                    assert abs(avg[col] - avg[j] - means[t, j, c, 0]) < 1e-13
                    if j == 0 and control != "linearized":
                        for p, r in zip(prev.PHASES, means[t, j, c], strict=True):
                            assert (
                                abs(r - ref["profiles"][tag]["gains"][control][p])
                                < 1e-13
                            )
                    for r, phase in enumerate(prev.PHASES[:2]):
                        key = f"{tag}/{k}/{control}/{phase}"
                        rows[key] = {
                            "mean": float(means[t, j, c, r]),
                            "byTrial": (
                                n[:, t, j, c, r].sum(-1) / d[:, r].sum(-1)
                            ).tolist(),
                        }
                        draws.append(boot[:, t, j, c, r])
    assert len(rows) == len(draws) == 160
    critical = fit.prior.old.crossed.intervals(rows, draws)
    return {"critical": critical, "rows": rows, "profiles": profiles}


def report(locks):
    ref = fit.prior.study.policy.reference("2862-confirmed", SOURCE)
    path = prev.cohorts.ROOT / "rtm-autoresearch-2769-verification.json"
    assert fit.model.sha(path) == old.BASELINE
    base = json.loads(path.read_text())
    methods, scalar, idx, _ = prev.material(skip.LOCK)
    reads, checks = transfer(locks)
    ids = set()
    stats = []
    errors = {}
    for i, n in enumerate(read.panels.TRIALS):
        pred, _ = prev.forecasts(n, methods, scalar, idx[i])
        target, _ = policy.policy(n, pred)
        q, errors[str(n)] = forecasts(n, reads, idx[i], target)
        gain, den, loss = old.risks(n, q, ids, base["hashes"][i])
        stats.append((contrasts(gain), den, loss))
        print(n, len(ids), file=sys.stderr, flush=True)
    assert len(ids) == 81920
    result = analyze(*(np.stack(x) for x in zip(*stats, strict=True)), ref)
    return {
        "run": 2878,
        "source": SOURCE,
        "input": INPUT,
        "ports": dict(zip(PORTS, locks, strict=True)),
        "audit": checks,
        "errors": errors,
        "ids": len(ids),
        "draws": prev.cohorts.DRAWS,
        "seeds": prev.SEEDS,
        **result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1:]), sort_keys=True, indent=2, allow_nan=False))
