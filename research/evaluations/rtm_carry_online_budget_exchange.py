"""R3429–3436. Exchange only the late decision, holding the starting policy fixed."""

import json

import numpy as np
import rtm_carry_online_budget_increment as prior

joint = prior.joint
data = prior.data
REF = data.root / "rtm-autoresearch-3428-increment.json"
SEEDS = (342901, 342902, 342903, 342904)
NAMES = prior.NAMES[1:]


def exchange(d, pairs, r, t):
    i = r + 5
    y = d["targets"][i, :, None, :]
    first = d["first"][i, t]
    diff = d["second"][i, t] - first
    start = d["nextStep"][i]
    eligible = start > d["arrival"][i]
    live = (np.arange(64) >= start[:, None, None]) & eligible[:, None, None]
    b = (2 * (y - first) * diff * live).mean(-1)
    a = (diff**2 * live).mean(-1)
    gains = []
    for initial, refresh in pairs:
        old = initial[prior.IDX, r, t]
        new = refresh[prior.IDX, r, t]
        # Both arms share the comparator on all early or ineligible requests.
        base = first + np.where(live, new[1:, ..., None], old[1:, ..., None]) * diff
        switched = first + np.where(live, new[:1, ..., None], old[1:, ..., None]) * diff
        assert not np.where(live, 0, base - switched).any()
        raw = ((base - y) ** 2 - (switched - y) ** 2).mean(-1)

        def advantage(x):
            return (x[:1] - x[1:]) * (b - (x[:1] + x[1:]) * a)

        np.testing.assert_allclose(raw, advantage(new), atol=1e-15, rtol=0)
        gains.append(np.concatenate([raw, advantage(old)]))
    return np.mean(gains, 0)


def report():
    previous = json.loads(REF.read_text())
    assert previous["run"] == 3428
    errors = []
    tags = []
    e = joint.score.fit.request.inputs()[-2:, ..., 0]
    blocks = []
    keys, _, datasets, pairs = zip(*prior.panel(), strict=True)
    assert previous["sources"] == {
        k: data.sha(p) for k, p in zip(keys, prior.SOURCES, strict=True)
    }
    for r, n in enumerate(data.RUNS[5:]):
        gain = [
            [exchange(d, p, r, t) for d, p in zip(datasets, pairs, strict=True)]
            for t in range(2)
        ]
        for j, env in enumerate(("usual", "shifted")):
            variants = []
            for t, s in enumerate(("alarm", "fourth")):
                tags.append(f"{n}/{env}/{s}")
                variants.append(
                    np.stack(
                        [
                            np.concatenate(
                                [
                                    joint.group(
                                        e[r, t, h : h + 32],
                                        effects[:, h : h + 32],
                                        d["weight"][r + 5, t, 0, h : h + 32],
                                    )
                                    for h in range(128 * j, 128 * (j + 1), 32)
                                ],
                                1,
                            ).T
                            for d, effects in zip(datasets, gain[t], strict=True)
                        ],
                        1,
                    )
                )
            x = np.stack(variants, 1)
            assert x.shape == (128, 2, 4, 6)
            counts = np.random.default_rng(SEEDS[2 * r + j]).multinomial(
                32, [1 / 32] * 32, (20000, 4)
            )
            simulated = counts.reshape(-1, 128) @ x.reshape(128, -1) / 128
            blocks.append(
                np.concatenate([x.mean(0)[None], simulated.reshape(-1, 2, 4, 6)])
            )
    z = np.concatenate(blocks, 1)
    z = np.concatenate([z, z.mean(1, keepdims=True)], 1)
    tags.append("average")
    values = z[..., :3].reshape(20001, -1)
    assert values.shape == (20001, 108)
    points = values[0]
    critical, low = joint.simultaneous.simultaneous(points, values[1:])
    sd = values[1:].std(0, ddof=1)
    records = {}
    for i, (gain, held) in enumerate(zip(points, z[0, ..., 3:].ravel(), strict=True)):
        tag, key, control = tags[i // 12], keys[(i // 3) % 4], NAMES[i % 3]
        delta = previous["contrasts"][f"{key}/{tag}/internal-minus-{control}"]["mean"]
        errors.append(abs(gain - held - delta))
        records[f"{key}/{tag}/{control}"] = {
            "mean": float(gain),
            "held": float(held),
            "se": float(sd[i]),
            "lower": None if low is None else float(low[i]),
        }
    assert len(records) == 108 and max(errors) < 1e-15
    return {
        "run": 3436,
        "source": data.sha(REF),
        "seeds": SEEDS,
        "draws": 20000,
        "eligible": int(
            (datasets[0]["nextStep"][5:] > datasets[0]["arrival"][5:]).sum()
        ),
        "contrasts": records,
        "maxError": float(max(errors)),
        "critical": critical,
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
