"""Independently audit all held-out gains and the order robustness decision."""

import json

import numpy as np
import rtm_carry_online_budget_order_score as score

data, train, fit = score.data, score.train, score.fit
PATH = data.root / "rtm-autoresearch-3324-orders.json"


def validate_readers(z, stage, x, h):
    w = z["w_mlp"]
    hidden = np.tanh(x @ w[:112].reshape(16, 7) + w[112:119])
    mlp = hidden @ w[119:126] + w[126]
    x, y = x[:, :8], x[:, 8:]
    w = z["w_direct"]
    v = (x @ w[0]) * (y @ w[1])
    direct = v[:, ::2] - v[:, 1::2]
    raw = {"direct": direct[:, 3] - direct.mean(1), "mlp": mlp}
    for name, kind in (("mixed", "mixed"), ("linearized", "internal")):
        w = z["w_" + kind]
        raw[name] = np.einsum("bi,ij,bj->b", x @ w[0], h, y @ w[1])
    for name, ref in raw.items():
        np.testing.assert_allclose(ref, z[stage + "_" + name], rtol=0, atol=1e-10)


def by_interval(x, r, t):
    i = r + 5
    y = x["targets"][i, :, None, :]
    p = x["first"][i, t]
    delta = x["second"][i, t] - p
    late = np.arange(64) >= x["nextStep"][i, :, None, None]
    w = x["weight"][i, t, 0]
    moments = (2 * (y - p) * delta, delta**2)
    table = {}
    for j, env in enumerate(data.primary.gate.prior.ENVS):
        for phase, m in zip(data.PHASES, x["masks"][i], strict=True):
            active = m & ((np.arange(256) // 128 == j)[:, None])
            key = f"{data.RUNS[i]}/{env}/{data.primary.SCHEDULES[t]}/{phase}"
            table[key] = np.array(
                [
                    [
                        (v * block * active[:, None]).sum(-1) * w / active.sum()
                        for v in moments
                    ]
                    for block in (~late, late)
                ]
            )
    return table


def check_axes():
    # Distinct synthetic effects for both axes, whose lengths happen to match.
    x = {
        "first": np.full((7, 2, 256, 9, 64), 0.5),
        "second": np.full((7, 2, 256, 9, 64), 0.75),
        "targets": np.zeros((7, 256, 64), dtype=bool),
        "weight": np.full((7, 2, 1, 256, 9), 1 / 18),
        "masks": np.ones((7, 6, 256, 64), dtype=bool),
        "arrival": np.zeros((7, 256), dtype=int),
        "nextStep": np.full((7, 256), 32),
    }
    x["targets"][-1] = True
    x["second"][:, 1] = 0.25
    # The first schedule predicts 0.75, the other 0.25. Each is assigned
    # half the mass. Trial 3086 has label zero and trial 3246 has label one.
    old = np.ones((6, 2, 2, 256, 9))
    new = old.copy()
    new[0] = 0
    records, _ = train.trial.evaluate(x, old, new)
    for i, n in enumerate(data.RUNS[5:]):
        for t, s in enumerate(data.primary.SCHEDULES):
            full = (-5 if i == t else 3) / 32
            v = records[f"{n}/{data.primary.gate.prior.ENVS[0]}/{s}/all"]
            np.testing.assert_allclose(
                v[[0, 6, 8]], [full / 2, full, full], atol=1e-15, rtol=0
            )
    # Strict ties must not count as an advantage, even with no guard loss.
    rows = {k: np.ones(10) for k in records}
    assert not score.summarize(rows)["conditionPass"]
    for row in rows.values():
        row[0] = 2.0
    assert score.summarize(rows)["conditionPass"]
    rows[next(k for k in rows if k.endswith("/fault"))][0] = -1
    assert not score.summarize(rows)["conditionPass"]


def audit(path=PATH, output=train.output, stages=None, prior=None, fewer_losses=False):
    check_axes()
    doc = json.loads(path.read_text())
    if stages is None:
        stages = fit.PATH, train.trial.update.PATH
    x = fit.prev.load()
    tables = {(r, t): by_interval(x, r, t) for r in range(2) for t in range(2)}
    with np.load(fit.base.rank.PATH) as f:
        h = f["h"][3] / f["scale"]
    errors = []
    seen = set()
    rows = []
    for seed in train.SEEDS:
        record = doc["repeats"][str(seed)]
        assert data.sha(output(seed)) == record["weights"]
        with np.load(output(seed)) as z:
            seen.add(z["order"].tobytes())
            a = []
            for stage, source in zip(train.STAGES, stages, strict=True):
                with np.load(source) as original:
                    validate_readers(z, stage, original["unique"], h)
                    values = np.stack(
                        [z[stage + "_" + name] for name in score.METHODS[:6]]
                    )
                    stage_rates = 1 / (
                        1 + 0.25 * np.exp(-2 * values[:, original["index"]])
                    )
                    if stage == "initial":
                        a.append(stage_rates)
                    else:
                        after = a[0].copy()
                        i, t, m, u = original["positions"]
                        after[:, i, t, m, u] = stage_rates
                        a.append(after)
        row = {}
        for (r, t), table in tables.items():
            initial, refresh = (v[:, r, t] for v in a)
            one = np.ones_like(initial[0])
            b = np.concatenate(
                [initial, np.stack((initial[0], initial[0], one, one / 5))]
            )
            c = np.concatenate([refresh, np.stack((initial[0], one, one, one / 5))])
            for tag, ((b0, a0), (b1, a1)) in table.items():
                val = (b * (b0 - b * a0) + c * (b1 - c * a1)).sum((1, 2))
                row[tag] = val
                errors.extend(abs(val - record["rows"][tag]))
        rows.append(row)
    assert len(seen) == 5 and len(errors) == 2400 and max(errors) < 1e-15
    # Recompute the decision from unrounded saved effects.
    rows = [r["rows"] for r in doc["repeats"].values()]
    means = np.stack(
        [
            np.mean([v for k, v in row.items() if k.endswith("/all")], axis=0)
            for row in rows
        ]
    )
    avg = {k: np.mean([r[k] for r in rows], axis=0) for k in rows[0]}
    passed = True
    for i, method in enumerate(score.METHODS[1:], 1):
        wins = int(np.sum(means[:, 0] > means[:, i]))
        assert wins == doc["orderWins"][method]
        improve = sum(v[0] > v[i] for k, v in avg.items() if k.endswith("/all"))
        assert improve == doc["average"]["wins"][i - 1]
        lost = [
            sum(v[j] < 0 for k, v in avg.items() if not k.endswith("/all"))
            for j in (0, i)
        ]
        assert lost == [doc["average"]["losses"][j] for j in (0, i)]
        passed = (
            passed
            and improve >= 5
            and lost[0] <= lost[1]
            and means[:, 0].mean() > means[:, i].mean()
            and (method not in score.FOCUS or wins >= 4)
        )
    if prior is not None:
        assert data.sha(prior) == doc["source"]
        ref = json.loads(prior.read_text())
        old = ref["average"]["rows"]
        wins = sum(avg[k][0] > v[0] for k, v in old.items() if k.endswith("/all"))
        original = np.array(
            [ref["repeats"][str(seed)]["mean"][0] for seed in train.SEEDS]
        )
        orders = int((means[:, 0] > original).sum())
        assert orders == doc["overPriorOrders"] and wins == doc["overPriorConditions"]
        passed = (
            passed
            and orders >= 4
            and wins >= 5
            and means[:, 0].mean() > original.mean()
            and sum(v[0] < 0 for k, v in avg.items() if not k.endswith("/all"))
            + int(fewer_losses)
            <= sum(v[0] < 0 for k, v in old.items() if not k.endswith("/all"))
        )
    assert bool(passed) == doc["pass"]
    print(
        "unique schedules",
        len(seen),
        "scores",
        len(errors),
        "max",
        max(errors),
        "pass",
        doc["pass"],
    )


if __name__ == "__main__":
    audit()
