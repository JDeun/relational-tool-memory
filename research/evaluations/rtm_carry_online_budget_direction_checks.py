"""Independently check R3276 via pathwise gains and scalar normal equations."""

import json

import numpy as np
import rtm_carry_online_budget_direction as trial

d = trial.data
PATH = d.root / "rtm-autoresearch-3276-direction.json"


def classify(x, i, t):
    p, q = x["first"][i, t], x["second"][i, t]
    state = np.zeros_like(p, dtype=int)
    for h, (u, v) in enumerate(zip(x["arrival"][i], x["nextStep"][i], strict=True)):
        before = p[h, :, u, None]
        after = q[h, :, u, None]
        opposite = np.sign(p[h] - before) != np.sign(after - before)
        conflict = opposite & (p[h] != before) & (before != after)
        state[h, :, u:] = 3 * x["corrected"][i, h, :, None]
        late = max(u, v)
        state[h, :, late:] += 1 + conflict[:, late:].astype(int)
    np.testing.assert_array_equal(
        state, trial.cells(p, q, x["arrival"][i], x["nextStep"][i], x["corrected"][i])
    )
    return state


def verify():
    x = trial.load()
    doc = json.loads(PATH.read_text())
    assert doc["source"] == trial.LOCK and tuple(doc["methods"]) == trial.NAMES
    expected = np.zeros((7, 4, 2, 6))
    errors = []
    for i, n in enumerate(d.RUNS):
        for t, schedule in enumerate(d.primary.SCHEDULES):
            state = classify(x, i, t)
            p, q = x["first"][i, t], x["second"][i, t]
            y = x["targets"][i, :, None, :]
            delta = q - p
            for k, policy in enumerate(d.POLICIES):
                weight = x["weight"][i, t, k, ..., None]
                for j, term in enumerate(((y - p) * delta, delta**2)):
                    expected[i, k, j] += np.bincount(
                        state.ravel(), weights=(weight * term).ravel(), minlength=6
                    )
                table = doc["policies"][policy]["trials"][str(n)]
                for j, name in enumerate(trial.NAMES):
                    alpha = np.array(table["rates"][name])[state]
                    prob = (1 - alpha) * p + alpha * q
                    g = (weight * ((p - y) ** 2 - (prob - y) ** 2)).sum(1)
                    for r, env in enumerate(d.primary.gate.prior.ENVS):
                        sl = slice(128 * r, 128 * r + 128)
                        for key, mask in zip(d.PHASES, x["masks"][i], strict=True):
                            tag = f"{env}/{schedule}/{key}"
                            errors.append(
                                abs(table["rows"][tag][j] - g[sl][mask[sl]].mean())
                            )
    assert len(errors) == 2688 and max(errors) < 1e-15
    checks = 0
    for i, n in enumerate(d.RUNS):
        for k, policy in enumerate(d.POLICIES):
            rates = doc["policies"][policy]["trials"][str(n)]["rates"]
            train = sum(row[k] for r, row in enumerate(expected) if r != i)
            for name, groups in (
                ("six", [[j] for j in range(6)]),
                ("four", [[0], [1, 2], [3], [4, 5]]),
            ):
                for group in groups:
                    xy, xx = train[:, group].sum(1)
                    val = min(1.0, max(0.0, xy / xx)) if xx else 0.0
                    for j in group:
                        assert abs(rates[name][j] - val) < 1e-11
                        checks += 1
    print("pathwise errors", len(errors), max(errors), "coefficients", checks)


if __name__ == "__main__":
    verify()
