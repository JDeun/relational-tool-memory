"""R2867–2868. Recompute all scheduled predictions from conditionally executed reads."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_panel_skip as bench
import torch

policy, prev, fit, read = bench.policy, bench.prev, bench.fit, bench.read
SOURCE = "2c94b1544cf528732be5fdd6a118b320255b4b33449e28d6553e4e6a37d5e7f7"


def verify(lock, ts):
    assert (
        fit.model.sha(bench.PATH) == lock
        and fit.model.sha(bench.PATH.with_suffix(".json")) == ts
    )
    timing = json.loads(bench.PATH.with_suffix(".json").read_text())
    assert (
        timing["source"] == bench.LOCK
        and timing["batch"] == 256
        and timing["threads"] == 4
    )
    x, expected = bench.inputs()
    idx = prev.NAMES.index
    assert idx("internal") == 0 and idx("direct") == 2
    raw = {}
    with np.load(bench.PATH) as f:
        assert str(f["source"]) == bench.LOCK
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        for label, paths in bench.MODES.items():
            raw[label] = {}
            times = timing["times"][label]
            eligible = x[..., 0, 1, 3] == 1
            included = eligible.take(paths, axis=3)
            for name in bench.ORDER:
                v = f[label + "_" + name]
                method = "direct" if name == "gatedDirect" else "internal"
                y = expected[method]
                target = (
                    y
                    if name == "internal"
                    else np.where(eligible[..., None, None], y, 0.0)
                )
                np.testing.assert_allclose(v, target, atol=1e-9, rtol=0)
                raw[label][name] = np.tanh(v[..., 0, :]) - np.tanh(v[..., 1, :])
                stat = times[name]
                assert len(stat["seconds"]) == len(stat["errors"]) == 3
                assert 0 < min(stat["seconds"]) and max(stat["errors"]) < 1e-9
                assert np.median(stat["seconds"]) == stat["median"]
                assert stat["reads"] == 2 * (
                    included.size if name == "internal" else included.sum()
                )
    return raw


def rebuild(i, n, raw, weights, fixed, target):
    d, stops, _, live, combined, stats = read.load(n)
    j = read.panels.archive.inputs(n)[3]
    h, p = np.indices((256, 9))
    values = target.copy()
    errors = []
    for t, stop in enumerate(stops):
        pos = h, p, stop
        chosen = j[pos]
        wrong = (d["flips"] >> chosen) & 1
        b = d["base"]
        columns, f, active = fit.train.features(
            b, d["verified"][h, p, chosen], d["steps"][h, stop], stop, wrong
        )
        _, x, _ = fit.base.prior.features(columns, b, f, stats[pos], combined[pos])
        assert (live[pos] <= active).all()
        for name in bench.ORDER:
            z = raw[name][i, t]
            theta = weights["direct" if name == "gatedDirect" else "internal"]
            a = fit.gate(
                *(torch.from_numpy(u) for u in (x, fixed, z, theta, live[pos]))
            ).numpy()
            prob = fit.prior.prediction(a, b, f)
            np.testing.assert_array_equal(prob[~active], b[~active])
            column = ("gated", *policy.CONTROLS).index(name)
            errors.append(float(abs(prob - target[t, column]).max()))
            values[t, column] = prob
        count, err = prev.score.trial.prefix.audit(
            np.moveaxis(values[t], 0, -1), d["steps"], d["flips"]
        )
        assert count > 0 and err < 1e-10
    assert max(errors) < 1e-10
    return values, max(errors)


def report(lock, ts):
    ref = fit.prior.study.policy.reference("2862-confirmed", SOURCE)
    raw = verify(lock, ts)
    methods, scalar, idx, _ = prev.material(bench.LOCK)
    fixed = fit.fixed().numpy()
    with np.load(fit.PATH) as f:
        weights = {k: f[k + "_theta"] for k in ("internal", "direct")}
    path = prev.cohorts.ROOT / "rtm-autoresearch-2769-verification.json"
    assert fit.model.sha(path) == prev.old.BASELINE
    baseline = json.loads(path.read_text())
    errors = {k: [] for k in raw}
    totals = {k: [] for k in raw}
    ids = {k: set() for k in raw}
    for i, n in enumerate(read.panels.TRIALS):
        pred, _ = prev.forecasts(n, methods, scalar, idx[i])
        target, _ = policy.policy(n, pred)
        for mode, v in raw.items():
            values, err = rebuild(i, n, v, weights, fixed, target)
            errors[mode].append(err)
            totals[mode].append(
                prev.old.risks(n, values, ids[mode], baseline["hashes"][i])
            )
        print(n, len(ids["weighted"]), file=sys.stderr, flush=True)
    summary = {}
    assert len(ids["weighted"]) == 81920 and ids["weighted"] == ids["equal"]
    for mode, values in totals.items():
        gain, d, loss = (np.stack(v) for v in zip(*values, strict=True))
        gaps = []
        for i, env in enumerate(("usual", "shifted")):
            sl = slice(i * 128, (i + 1) * 128)
            for t, name in enumerate(prev.cohorts.SCHEDULES):
                profile = ref["profiles"][f"{env}/{name}"]
                brier = loss[:, t, :, sl].mean((0, 2))
                for j, k in enumerate(("gated", *policy.CONTROLS)):
                    gaps.append(abs(brier[j] - profile["brier"][k]))
                effect = gain[:, t, :, :, sl].sum((0, 3)) / d[..., sl].sum((0, 2))
                for j, k in enumerate(policy.CONTROLS):
                    for r, phase in enumerate(policy.PHASES):
                        gaps.append(abs(effect[j, r] - profile["gains"][k][phase]))
        assert len(gaps) == 200 and max(gaps) < 1e-11
        summary[mode] = {
            "probability": max(errors[mode]),
            "brierOrGain": float(max(gaps)),
            "metrics": len(gaps),
        }
    return {
        "run": 2868,
        "source": SOURCE,
        "reads": lock,
        "timing": ts,
        "checks": summary,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(
        json.dumps(
            report(sys.argv[1], sys.argv[2]), sort_keys=True, indent=2, allow_nan=False
        )
    )
