"""R3421–3428. Estimate the extra benefit of a refresh using matched hold policies."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_joint as joint
import rtm_carry_online_budget_netloss_score as net

data = joint.data
NAMES = ("internal", "direct", "mlp", "linearized")
COLUMNS = (*NAMES, *("internal-minus-" + k for k in NAMES[1:]))
IDX = [joint.score.METHODS.index(k) for k in NAMES]
SEEDS = (342101, 342102, 342103, 342104)
SOURCES = (joint.cause.REF, joint.downside.REF, joint.SOURCE, net.PATH)


def panel():
    assert data.sha(joint.SOURCE) == joint.LOCK
    yield from joint.policies()
    d, docs = joint.cause.validate()
    previous = json.loads(net.PATH.read_text())
    assert previous["run"] == 3420
    pairs = []
    for seed in joint.downside.SEEDS:
        f = net.study.output(seed)
        assert data.sha(f) == previous["repeats"][str(seed)]["weights"]
        with patch.object(joint.cause.study, "output", net.study.output):
            first, last, _ = joint.cause.read(seed, docs)
        pairs.append((first, last))
    yield "3420", previous["average"]["rows"], d, pairs


def benefit(d, pairs, r, t):
    i = r + 5
    p = d["first"][i, t]
    delta = d["second"][i, t] - p
    y = d["targets"][i, :, None, :]
    late = np.arange(64) >= d["nextStep"][i, :, None, None]
    absent = d["nextStep"][i] <= d["arrival"][i]
    b = (2 * delta * (y - p) * late).mean(-1)
    a = (delta**2 * late).mean(-1)
    increments = []
    refreshed = []
    for first, last in pairs:
        old = first[IDX, r, t]
        new = last[IDX, r, t]
        change = (new - old) * (b - (new + old) * a)
        assert not change[:, absent].any()
        # Check every path with raw squared errors, including the hold counterfactual.
        pred = p + np.where(late, new[..., None], old[..., None]) * delta
        held = p + old[..., None] * delta
        np.testing.assert_allclose(
            change, ((held - y) ** 2 - (pred - y) ** 2).mean(-1), rtol=0, atol=1e-15
        )
        increments.append(change)
        refreshed.append(((p - y) ** 2 - (pred - y) ** 2).mean(-1))
    return np.concatenate([np.mean(increments, 0), np.mean(refreshed, 0)])


def report():
    keys, rows, datasets, pairs = zip(*panel(), strict=True)
    assert keys == ("3324", "3372", "3392", "3420")
    e = joint.score.fit.request.inputs()[-2:, ..., 0]
    blocks = []
    errors = []
    tags = []
    for r, n in enumerate(data.RUNS[5:]):
        computed = [
            [benefit(d, p, r, t) for d, p in zip(datasets, pairs, strict=True)]
            for t in range(2)
        ]
        for j, env in enumerate(("usual", "shifted")):
            by_schedule = []
            for t, s in enumerate(("alarm", "fourth")):
                name = f"{n}/{env}/{s}"
                tags.append(name)
                by_variant = []
                for m, gain in enumerate(computed[t]):
                    w = datasets[m]["weight"][r + 5, t, 0]
                    jack = np.concatenate(
                        [
                            joint.group(
                                e[r, t, h : h + 32], gain[:, h : h + 32], w[h : h + 32]
                            )
                            for h in range(j * 128, (j + 1) * 128, 32)
                        ],
                        axis=1,
                    )
                    ref = np.array(rows[m][name + "/all"])
                    errors.extend(abs(jack[4:].mean(1) - ref[IDX]))
                    errors.append(
                        abs(
                            jack[0].mean()
                            - (ref[0] - ref[joint.score.METHODS.index("hold")])
                        )
                    )
                    by_variant.append(
                        np.concatenate((jack[:4], jack[:1] - jack[1:4]), axis=0).T
                    )
                by_schedule.append(np.stack(by_variant, 1))
            x = np.stack(by_schedule, 1)
            assert x.shape == (128, 2, 4, 7)
            counts = np.random.default_rng(SEEDS[2 * r + j]).multinomial(
                32, [1 / 32] * 32, (20000, 4)
            )
            sample = counts.reshape(20000, 128) @ x.reshape(128, -1) / 128
            blocks.append(
                np.concatenate([x.mean(0)[None], sample.reshape(20000, 2, 4, 7)])
            )
    assert len(errors) == 160 and max(errors) < 1e-15
    z = np.concatenate(blocks, 1)
    tags.append("average")
    full = np.concatenate([z, z.mean(1, keepdims=True)], 1).reshape(20001, -1)
    assert full.shape == (20001, 252)
    point, draws = full[0], full[1:]
    critical, low = joint.simultaneous.simultaneous(point, draws)
    scales = draws.std(0, ddof=1)
    labels = [
        f"{key}/{tag}/{effect}" for tag in tags for key in keys for effect in COLUMNS
    ]
    assert len(set(labels)) == 252
    return {
        "run": 3428,
        "seeds": SEEDS,
        "draws": len(draws),
        "critical": critical,
        "sources": {k: data.sha(p) for k, p in zip(keys, SOURCES, strict=True)},
        "maxError": float(max(errors)),
        "contrasts": {
            label: {
                "mean": float(point[i]),
                "se": float(scales[i]),
                "lower": None if low is None else float(low[i]),
            }
            for i, label in enumerate(labels)
        },
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
