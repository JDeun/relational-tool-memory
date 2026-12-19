"""R1727. Reuse archived observations under an abrupt reliability reversal."""

import json
from itertools import product
from math import comb

import numpy as np
import rtm_trust_cause_reply_trial as trial
import torch

seal = trial.seal
rates = seal.hist.REGIMES


def probabilities(switched):
    table = np.zeros((8, 8, 8, 2))
    brute = np.zeros_like(table)
    for low, high in (rates, rates[::-1]):
        steps = np.array([low] * 4 + [high if switched else low] * 4)
        for n, r in enumerate(steps):
            a, b = min(n, 4), max(n - 4, 0)
            for i, j in product(range(a + 1), range(b + 1)):
                t = steps[4]
                w = (
                    comb(a, i)
                    * low**i
                    * (1 - low) ** (a - i)
                    * comb(b, j)
                    * t**j
                    * (1 - t) ** (b - j)
                )
                table[n, i, j] += w * np.array([1 - r, r]) / 2
        for seq in product(range(2), repeat=8):
            w = np.prod(np.where(seq, steps, 1 - steps)) / 2
            for n, u in enumerate(seq):
                brute[n, sum(seq[: min(n, 4)]), sum(seq[4:n]), u] += w
    np.testing.assert_allclose(table, brute, rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        table.sum((1, 2)), np.tile([0.87, 0.13], (8, 1)), rtol=0, atol=1e-14
    )
    return table


def count_weights(table):
    by_count = np.zeros((2, 8, 8))
    for n, i, j in np.argwhere(table.sum(-1) > 0):
        by_count[:, i + j, n] += table[n, i, j]
    return by_count


def extra(n, seen, q, z):
    # Index only the count of completed corrections, never the current bit.
    p = z[..., 1].sum(-1)
    short = np.minimum(n, 1)
    reset = np.where(n < 4, n, n - 4)
    pairs = {}
    for k, h in (("last", short), ("reset", reset)):
        w = seal.hist.recover(
            q[:, None],
            seal.hist.posterior(h)["updated"],
            (np.arange(8)[:, None] <= h) & seen,
        )
        pairs[k] = p[:2, None] + w * (p[2] - p[:2, None])
    return pairs


def losses(n, seen, q, z, pol, y, switched):
    table = probabilities(switched)
    mass = count_weights(table)
    if not switched:
        ref = sum(seal.hist.event_mass(np.arange(8), r) for r in rates) / 2
        np.testing.assert_allclose(mass, ref, atol=1e-14, rtol=0)
    result = {
        k: trial.grade.integrate(pol[k], y, mass[:, :, n])
        for k in ("updated", "fixed", "trust", "internal", "omit")
    }
    views = extra(n, seen, q, z)
    reset_mass = np.zeros_like(mass)
    for count, i, j in np.argwhere(table.sum(-1) > 0):
        reset_mass[:, i if count < 4 else j, count] += table[count, i, j]
    result["reset"] = trial.grade.integrate(views["reset"], y, reset_mass[:, :, n])
    last_mass = mass.copy()
    for t in range(1, 8):
        last_mass[:, :, t] = mass[:, :, 1]
    if switched:
        last_mass[:, :, 4] = 0
        for a, b in (rates, rates[::-1]):
            last_mass[:, :2, 4] += np.outer([1 - b, b], [1 - a, a]) / 2
    result["last"] = trial.grade.integrate(views["last"], y, last_mass[:, :, n])
    # If the reversal is disclosed, use all pre- and post-change corrections
    # to estimate the current error probability under the two known schedules.
    p = z[..., 1].sum(-1)
    oracle = np.zeros_like(y, dtype=float)
    for t, i, j in np.argwhere(table.sum(-1) > 0):
        mask = n == t
        weights = table[t, i, j]
        r = weights[1] / weights.sum()
        w = seal.hist.recover(q[:, mask], r, seen[mask])
        pred = p[:2, mask] + w * (p[2, mask] - p[:2, mask])
        oracle[mask] += (weights[:, None] * (pred - y[mask]) ** 2).sum(0)
    result["schedule"] = oracle
    for key in ("reset", "schedule"):
        np.testing.assert_allclose(
            result[key][n < 4], result["updated"][n < 4], rtol=0, atol=1e-12
        )
    if not switched:
        np.testing.assert_allclose(oracle, result["updated"], rtol=0, atol=1e-12)
    return result


def report():
    items, key, counts, _, policy = seal.load()
    n, seen, q, z = seal.hist.inputs(seal.panel.PATH, seal.sha(seal.panel.PATH))
    np.testing.assert_array_equal(n, counts.ravel())
    pol = {k: v.reshape(2, 8, -1) for k, v in policy.items()}
    path = seal.root / "rtm-autoresearch-1725-trial.json"
    reference = json.loads(path.read_bytes())
    assert reference["seal"] == key
    y = []
    for item in items:
        v = item["version"]
        raw = seal.target(v)
        assert seal.sha(raw) == reference["source"][str(v)]["sha256"]
        y.append(trial.decode(item, trial.panel.b.fresh.read(raw), key)[0])
    y = np.stack(y).ravel()
    bootstrap = trial.grade.prev.previous.old.earlier.score.draws()
    results = {}
    for scenario in ("static", "reversed"):
        loss = losses(n, seen, q, z, pol, y, scenario == "reversed")
        result = {}
        for name, start in (("usual", 0), ("shifted", 4)):
            sl = slice(start, start + 4)
            valid = np.array([e["matched"] for e in items[sl]], bool)

            def take(a, sl=sl, valid=valid):
                return a.reshape(8, 32, 64)[sl][valid].reshape(4, 2, 8, 64)

            row = {}
            for period, mask in (("all", n >= 0), ("first", n < 4), ("later", n >= 4)):
                where = take(mask)
                brier = {k: float(take(v)[where].mean()) for k, v in loss.items()}
                if scenario == "static" and period == "all":
                    for k in ("internal", "trust", "fixed", "updated", "omit"):
                        assert (
                            abs(
                                brier[k]
                                - reference["panels"][name]["mixture"]["brier"][k]
                            )
                            < 1e-12
                        )

                def compare(better, reference, take=take, loss=loss, where=where):
                    return trial.grade.score.compare(
                        take(loss[reference] - loss[better]), where, bootstrap
                    )

                stats = {
                    k: compare(k, "updated")
                    for k in (
                        "internal",
                        "reset",
                        "last",
                        "schedule",
                        "fixed",
                        "trust",
                        "omit",
                    )
                }
                stats["fixedVsTrust"] = compare("fixed", "trust")
                stats["updatedVsFixed"] = compare("updated", "fixed")
                row[period] = {"n": int(where.sum()), "brier": brier, "gains": stats}
            result[name] = row
        results[scenario] = result
    for name in ("usual", "shifted"):
        for k in ("trust", "fixed", "omit"):
            for period in ("first", "all", "later"):
                a, b = [v[name][period]["brier"][k] for v in results.values()]
                assert abs(a - b) < 1e-12
    return {
        "run": 1727,
        "exploratory": True,
        "source": seal.sha(path),
        "seal": key,
        "scenarios": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
