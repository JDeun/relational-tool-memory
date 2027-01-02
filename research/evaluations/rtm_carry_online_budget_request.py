"""R3277–3284. Compare current effects with both branches saved at request time."""

import json

import numpy as np
import rtm_carry_online_budget_direction as prev
import rtm_carry_online_current_second_receipt as receipt

data = prev.data
DIRECTION = data.root / "rtm-autoresearch-3276-direction.json"
NAMES = (*prev.NAMES, "request")
SOURCES = (
    *receipt.LOCKS,
    "3faca510590153931e08fd64dfdc532e75fa76535a46bc997933ba0bd044242a",
)


def inputs():
    paths = (
        *[receipt.archive.PATHS[n] for n in receipt.rep.TRIALS],
        receipt.panel.PATH,
        data.fit.seal.frozen.PATH,
    )
    assert data.RUNS[:-1] == receipt.RUNS
    branches = []
    for n, path, key in zip(data.RUNS, paths, SOURCES, strict=True):
        assert data.sha(path) == key
        with np.load(path) as f:
            if n not in (3086, 3246):
                assert int(f["trial"]) == n
            branches.append(f["grid"][..., 5, :])
    grid = np.stack(branches)
    assert grid.shape == (7, 2, 256, 9, 4)
    e, q0, q1, v = np.moveaxis(grid, -1, 0)
    assert (e > 0).all() and (e < 1).all()
    np.testing.assert_allclose(e * (1 - e) * (q1 - q0) ** 2, v, rtol=0, atol=1e-14)
    with np.load(data.root / "rtm-autoresearch-3182-second-rank.npz") as f:
        assert tuple(f["runs"]) == data.RUNS[:-1]
        selected = f["x"][f["index"][..., -1]]
    with np.load(paths[-1]) as f:
        features = np.concatenate([selected, f["rows"][None]])
    np.testing.assert_array_equal(features[..., 1, 3], e)
    np.testing.assert_array_equal(features[..., 1, 4], q1 - q0)
    return grid


def classify(first, second, arrival, corrected, grid):
    e, q0, q1, _ = np.moveaxis(grid, -1, 0)
    expected = ((corrected - e) * (q1 - q0))[..., None]
    actual = second - first
    reverse = actual * expected < 0
    small = abs(actual) < abs(expected) * 0.5
    cell = 3 * corrected[..., None] + np.where(reverse, 2, small.astype(int))
    return np.where(np.arange(64) >= arrival[:, None, None], cell, 0)


def analyze(x, grid):
    base = prev.coefficients(x)
    rates, initial = prev.crossfit(base)
    prev.check_baselines(initial)
    assert (
        data.sha(DIRECTION)
        == "11c3240cff7e3d62264eb57c3530ffa478aabb29282851de1ad596901d56707f"
    )
    assert json.loads(DIRECTION.read_text())["policies"] == json.loads(
        json.dumps(prev.pack(rates, initial, prev.NAMES))
    )
    tables = []
    cells = []
    for i in range(7):
        batch = []
        states = []
        for t in range(2):
            p, q = x["first"][i, t], x["second"][i, t]
            codes = classify(p, q, x["arrival"][i], x["corrected"][i], grid[i, t])
            batch.append(
                prev.aggregate(
                    x["targets"][i], p, q, x["weight"][i, t], codes, x["masks"][i], 6
                )
            )
            states.append(codes)
        tables.append(np.concatenate(batch, 1))
        cells.append(states)
    tuned, test = prev.crossfit(
        np.stack(tables), lambda train: prev.optimize(train)[:, None, :]
    )
    groups = split(x, np.stack(cells), rates, tuned, test[..., 0] - initial[..., 3])
    both = np.concatenate([rates, tuned], axis=2)
    policies = prev.pack(both, np.concatenate([initial, test], axis=-1), NAMES)
    return {
        "run": 3284,
        "source": prev.LOCK,
        "branches": SOURCES,
        "methods": NAMES,
        "requestCells": [
            "confirmed",
            "confirmedSmall",
            "confirmedReverse",
            "corrected",
            "correctedSmall",
            "correctedReverse",
        ],
        "policies": policies,
        "timing": groups,
    }


def split(x, cells, rates, tuned, expected):
    order = x["nextStep"] <= x["arrival"]
    values = np.empty((7, 4, 2, 256, 64))
    maximum = 0
    for i in range(7):
        for t in range(2):
            p, q = x["first"][i, t], x["second"][i, t]
            old = prev.cells(p, q, x["arrival"][i], x["nextStep"][i], x["corrected"][i])
            y = x["targets"][i, :, None]
            for k in range(4):
                before = p + rates[i, k, 3][old] * (q - p)
                now = p + tuned[i, k, 0][cells[i, t]] * (q - p)
                diff = (before - y) ** 2 - (now - y) ** 2
                actual = (diff * x["weight"][i, t, k, ..., None]).sum(1)
                values[i, k, t] = actual
                for j, sl in enumerate((slice(128), slice(128, 256))):
                    for h, mask in enumerate(x["masks"][i]):
                        err = abs(
                            actual[sl][mask[sl]].mean()
                            - expected[i, k, (t * 2 + j) * 6 + h]
                        )
                        maximum = max(maximum, err)
    assert maximum < 1e-15
    effects = values.mean((2, 4)).transpose(1, 0, 2)
    return {
        "maxError": float(maximum),
        "early": int(order.sum()),
        "late": int((~order).sum()),
        "comparisons": {
            policy: {"early": float(v[order].mean()), "late": float(v[~order].mean())}
            for policy, v in zip(data.POLICIES, effects, strict=True)
        },
    }


if __name__ == "__main__":
    print(
        json.dumps(
            analyze(prev.load(), inputs()), indent=2, sort_keys=True, allow_nan=False
        )
    )
