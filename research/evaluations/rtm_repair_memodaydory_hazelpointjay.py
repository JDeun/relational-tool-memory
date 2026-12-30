"""Isolate prefix evidence from evaluation-set size using four nested comparisons."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_goldstonejay as b
import rtm_repair_memodaydory_mistclifftern as policy
from rtm_repair_memodaydory_granitepondtern import fresh
from rtm_repair_memodaydory_mistclifftern import a, contrast, posterior, q

SEEDS = range(242901001, 242901005)
ARMS = (
    "memory",
    "direct",
    "expanded",
    "external",
    "old",
    "shared",
    "short",
    "shortshared",
    "output",
    "zero",
    "opposite",
)


def shifted(seed, k):
    return int(fresh(seed - 100 * k, 60).permutation(4)[k // 2]) if k % 2 else 4


def limited(first, reply):
    take = np.arange(len(first)) < len(first) // 4
    return np.where(take, first, 3), np.where(take, reply, 0.0)


def episode(seed, k, n, trained, settings, prior, model, arm, *args, **kwargs):
    args0 = (seed, k, n, trained, settings, prior)

    def run(label):
        return policy.episode(
            *args0,
            label,
            *args,
            model=model,
            choose=b.choose,
            adapt=b.adjust,
            assign=shifted,
            **kwargs,
        )

    if arm not in ("short", "shortshared"):
        return run(arm)
    reference = policy.likelihood

    def restrict(st, trained, first, reply, check):
        return reference(st, trained, *limited(first, reply), check)

    with patch.object(policy, "likelihood", restrict):
        return run("memory" if arm == "short" else "shared")


def trial(seed, k, n, model, arms=ARMS, run=episode, assign=shifted):
    rows, obs, trace = {}, {}, {}
    for arm in arms:
        link, detail = [], []
        rows[arm] = run(
            seed, k, n, *model, arm, arm == "memory", link=link, details=detail
        )[0]
        trace[arm], obs[arm] = link, detail
    a.audit(rows)
    base, new = trace["old"], trace["memory"]
    prefix = np.arange(n * 2) // 2 % 2 == 0
    req = new[5]
    assert np.array_equal(req[::2], req[1::2])
    for arm, z in trace.items():
        for j in (0, 1, 4, 5, 7, 13, 14, 16, 18, 21, 22):
            np.testing.assert_array_equal(z[j], base[j], err_msg=f"{arm} shared {j}")
        assert rows[arm][1][:8] == rows["old"][1][:8]
        assert rows[arm][1][11:] == rows["old"][1][11:]
        np.testing.assert_array_equal(z[3][z[2] == base[2]], base[3][z[2] == base[2]])
        assert not np.any((z[2] != base[2]) & ~base[14])
        same = np.repeat((z[2] == new[2]).reshape(-1, 2).all(1), 2)
        np.testing.assert_array_equal(z[6][prefix & same], new[6][prefix & same])
        assert np.array_equal(z[11][~req], z[6][~req])
        if arm in (
            "fixed",
            "hold",
            "action",
            "memory",
            "expanded",
            "external",
            "direct",
            "output",
        ):
            assert np.array_equal(z[24][0], new[24][0])
            for j in (2, 3, 8, 10, 15):
                assert np.array_equal(
                    z[j], trace["fixed" if arm in ("hold", "fixed") else "memory"][j]
                )
            np.testing.assert_array_equal(z[19], new[19])
            if arm in ("hold", "action", "fixed"):
                np.testing.assert_array_equal(z[6][prefix], new[6][prefix])
        if not k % 2:
            np.testing.assert_array_equal(z[6], base[6])

    def counts(*x):
        return [int(v.sum()) for v in x]

    def difference(arm, mask, first):
        x = 3 if first else 0
        i = 6 if first else 11
        aa, bb = obs["memory"][x], obs[arm][x]
        keep = np.repeat(mask, 2)
        group = obs[arm][1]
        left = aa[keep]
        right = bb[keep]
        paired = left.reshape(-1, 2).all(1)
        other = right.reshape(-1, 2).all(1)
        return [
            int(mask.sum()),
            *q.hits(left),
            *q.hits(right),
            *counts(
                keep & (trace[arm][i] != new[i]),
                paired & ~other,
                other & ~paired,
                keep & aa & ~bb & ~group,
                keep & bb & ~aa & ~group,
                keep & aa & ~bb & group,
                keep & bb & ~aa & group,
            ),
        ]

    phases = {}
    switches = {}
    for key, z in trace.items():
        phases[key] = [
            difference(key, mask, early)
            for mask, early in (
                (np.ones(n, bool), True),
                (~req[::2], False),
                (req[::2], False),
                (prefix[::2], True),
                (~prefix[::2], True),
            )
        ]
        diff = z[2] != new[2]
        switches[key] = counts(
            new[14],
            new[4],
            prefix & diff,
            ~prefix & diff,
            z[3] != new[3],
            z[6] != new[6],
            z[11] != new[11],
            (z[11] != new[11]) & ~req,
            z[9] != new[9],
            z[10] != new[10],
        )
    if not k % 2:
        np.testing.assert_array_equal(new[11], base[11])
    work = new[23].tolist()
    assert work[0] <= work[1] <= work[2] and trace["expanded"][23][1] == work[2]

    cuts = {}
    front = prefix[::2]
    short = np.arange(n) < n // 4
    assert n % 8 == 0
    for key, ref in (("memory", "shared"), ("short", "shortshared")):
        assert np.array_equal(trace[key][24][0], trace[ref][24][0])
        for j in (2, 3, 6, 11):
            np.testing.assert_array_equal(trace[key][j][prefix], trace[ref][j][prefix])
            np.testing.assert_array_equal(trace[key][j][prefix], new[j][prefix])
        size = short if key == "short" else np.ones(n, bool)
        seen = prefix & np.repeat(size, 2) & new[14]
        layer = []
        for mask in ((~front) & short, (~front) & ~short):
            coords = np.repeat(mask, 2)

            def compare(x, coords=coords, key=key, ref=ref):
                left, right = obs[key][x][coords], obs[ref][x][coords]
                la, ra = left.reshape(-1, 2).all(1), right.reshape(-1, 2).all(1)
                return [*q.hits(left), *q.hits(right), *counts(la & ~ra, ra & ~la)]

            layer.append(
                [
                    int(mask.sum()),
                    *counts(
                        coords & (trace[key][2] != trace[ref][2]),
                        coords & (trace[key][3] != trace[ref][3]),
                    ),
                    compare(3),
                    compare(0),
                ]
            )
        cuts[key] = [int(seen.sum()), layer]
    assert cuts["short"][0] <= cuts["memory"][0]

    z = new[24][1][~prefix]
    return {
        "cuts": cuts,
        "work": work,
        "regime": assign(seed, k),
        "paths": rows,
        "phases": phases,
        "switches": switches,
        "channel": [
            round(float(t) * 1e6) for t in (*posterior(new[24][0]), z.mean(), z.std())
        ],
        "changes": {key: contrast(obs["memory"][:3], v[:3]) for key, v in obs.items()},
        "versus_old": {key: contrast(v[:3], obs["old"][:3]) for key, v in obs.items()},
    }


def batch(seed):
    fit = b.train(seed)
    model = b.unpack(fit["params"])
    data = [trial(seed + 100 * k, k, 1024, model) for k in range(8)]
    return [data, fit["quality"], fit["params"][-1]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
