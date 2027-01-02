"""Learn which past request to repeat from separately randomized interventions."""

import json

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_smallwoodhawk as c

SEEDS = range(330701001, 330701009)


class Randomized(c.Selector):
    def __init__(self, action):
        super().__init__()
        self.action = action

    def pick(self, key, f):
        return self.action


def collect(seed, i, k, coef, models, flips):
    index = int(r.a.stream(seed, 148, k).integers(3))
    policy = Randomized(index)
    inputs = (seed, k, r.q.u.KINDS[(i + k) % 4], (i + k) % 8 >= 4, coef, flips, models)
    _, ar, logs, p, base, checks, details = c.observations(*inputs, policy, r.surprise)
    selected = list(base)
    if details:
        t, actions, *_ = details
        assert (
            set(actions.values()) == {index}
            and len({z[0] for z in checks.values()}) == 1
        )
        selected[t] = checks["memory"][1]
    active, _ = r.play(ar, p, models, selected, False)
    empty, _ = r.play(ar, p, models, base, False)
    for row, control in zip(active, empty, strict=True):
        row[3]["direct"] = row[3]["memory"]
        row[3].update({"skip_" + key: y for key, y in control[3].items()})
    _, rows = r.score([(logs, active)], {key: (0, key) for key in active[0][3]})
    if not details:
        return None

    def benefit(key):
        return sum(
            (row[3]["brier_skip_" + key] - row[3]["brier_" + key]) / 1e9
            for row in rows[t : t + 4]
        )

    return i, index, policy.features, {key: benefit(key) for key in r.READERS}


def design(f):
    return f - f.mean(0)


def solve(X, y, keep):
    a = X[keep]
    b = y[keep]
    H = a.T @ a + 0.25 * np.eye(a.shape[1])
    w = np.linalg.solve(H, a.T @ b)
    assert abs(H @ w - a.T @ b).max() < 1e-10
    return w


def fit(logged):
    groups = np.array([z[0] for z in logged])
    actions = np.array([z[1] for z in logged])
    info = {
        "rows": len(groups),
        "actions": np.bincount(actions, minlength=3).tolist(),
        "arms": {},
    }
    params = {}
    for key in r.READERS:
        F = np.array([z[2][key] for z in logged])
        X = np.stack([design(f)[i] for f, i in zip(F, actions, strict=True)])
        y = np.array([z[3][key] for z in logged])
        checks = []
        for half in (0, 1):
            keep = (groups % 2) != half
            w = solve(X, y, keep)
            altered = y.copy()
            altered[~keep] = 20 - y[~keep]
            alt = solve(X, altered, keep)
            assert np.array_equal(w, alt)
            choices = [r.q.rank(f[:, 0] + design(f) @ w) for f in F[~keep]]
            assert choices == [r.q.rank(f[:, 0] + design(f) @ alt) for f in F[~keep]]
            checks.append(
                [len(choices), int((actions[~keep] == np.array(choices)).sum())]
            )
        w = solve(X, y, np.ones(len(y), bool))
        params["policy_" + key] = w
        info["arms"][key] = {
            "checks": checks,
            "gram": (X.T @ X).tolist(),
            "rhs": (X.T @ y).tolist(),
            "total": float(y.sum()),
        }
    return params, info


class Learned(c.Selector):
    def __init__(self, models):
        super().__init__()
        self.models = models

    def pick(self, key, f):
        tag = "memory" if key == "zero" else key
        return r.q.rank(f[:, 0] + design(f) @ self.models["policy_" + tag])


def teach(models, first, coef, n):
    logged = [
        collect(
            first + i,
            i,
            k,
            coef,
            models,
            r.model.damage(first + i, k, r.model.variant(first, k, i)),
        )
        for i in range(n)
        for k in range(8)
    ]
    params, info = fit([z for z in logged if z is not None])
    models.update(params)
    return info


def train(first, coef, n=8):
    models, curves = r.r.train(first, coef, n)
    curves["learner"] = teach(models, first + 30000, coef, n)
    return models, curves


def run(seed, k, kind, interrupt, coef, flips, models, **kw):
    return c.run(
        seed, k, kind, interrupt, coef, flips, models, select=Learned(models), **kw
    )


def study(seeds):
    return r.model.study(
        seeds,
        train=train,
        run=run,
        paths_fn=lambda: r.PATHS,
        cls=r.r.State,
        execute=r.r.forward,
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
