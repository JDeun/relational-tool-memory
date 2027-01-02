"""Learn a direction prior from the likelihood of later selected observations."""

import json

import numpy as np
import rtm_repair_memodaydory_dawnmeadowauk as m
from rtm_repair_memodaydory_dawnmeadowauk import a, b, e, f, h, j, rank, u, z

SEEDS = range(276501001, 276501009)


def evidence(path, alternate):
    when = path["when"]
    assert when is not None
    likelihood = []
    for n in range(when + 1, when + 4):
        ev = path["trace"][n][0][0]
        likelihood.append(
            [
                float((z.marginal(hist[n - 1][0]) * ev).sum())
                for hist in (path["ref"], alternate)
            ]
        )
    assert np.min(likelihood) > 0
    return np.prod(likelihood, axis=0)


def collect(first, weights, model, n=16):
    samples = []
    for idx, seed in enumerate(range(first, first + n)):
        params = j.h.fit(seed)
        for k in range(8):
            path = m.live(
                seed,
                k,
                u.KINDS[(idx + k) % 4],
                (idx + k) % 8 >= 4,
                params,
                weights,
                model,
                verify=False,
            )
            if path["when"] is None:
                continue
            _, initial, coef = z.start(params, k % 2)
            other = m.replay(path["trace"], initial, coef, model, path["when"])
            samples.append(evidence(path, other))
            assert all(not row[1].done for row, _ in path["logs"])
    return np.stack(samples)


def fit(samples):
    first, second = samples.T
    delta = first - second
    if np.max(abs(delta)) < 1e-14:
        return 0.5

    def grad(w):
        return float(np.mean(-delta / (w * first + (1 - w) * second)))

    if grad(0) >= 0:
        return 0.0
    if grad(1) <= 0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if grad(mid) > 0:
            hi = mid
        else:
            lo = mid
    assert abs(grad(mid)) < 1e-10
    return float(mid)


def average(weight, left, right):
    return weight * left + (1 - weight) * right


def read(path, model, w, swap):
    ref, bad = (path["bad"], path["ref"]) if swap else (path["ref"], path["bad"])
    when = path["when"]
    out = []
    prior = w
    neutral = 0.5
    for n, (info, _) in enumerate(path["trace"]):
        if when is None or n <= when:
            out.append((path["logs"][n][1]["memory"], prior))
            continue
        yes, no = [z.marginal(data[n - 1][0]) for data in (ref, bad)]
        ev = info[0]
        mass = np.array([(yes * ev).sum(), (no * ev).sum()])
        joint = e.posterior(average(prior, yes, no), ev)
        blind = e.posterior(average(neutral, yes, no), ev)
        prior = float(prior * mass[0] / (prior * mass[0] + (1 - prior) * mass[1]))
        neutral = float(
            neutral * mass[0] / (neutral * mass[0] + (1 - neutral) * mass[1])
        )
        alt = average(prior, e.posterior(yes, ev), e.posterior(no, ev))
        assert abs(alt - joint).sum() < 1e-11
        preds = h.predict(joint, info, model)
        direct = h.predict(alt, info, model)["direct"]
        assert abs(preds["memory"] - direct).max() < 1e-11 and rank(
            preds["memory"]
        ) == rank(direct)
        out.append(
            (
                preds["memory"],
                prior,
                preds,
                direct,
                h.predict(blind, info, model),
                joint.sum(0),
            )
        )
    return out


def trial(seed, k, kind, interrupt, params, weights, model, w):
    path = m.live(seed, k, kind, interrupt, params, weights, model)
    when = path["when"]
    valid = read(path, model, w, False)
    opposite = read(path, model, w, True)
    for flag in (False, True, False):
        again = read(path, model, w, flag)
        for row, orig in zip(again, opposite if flag else valid, strict=True):
            assert row[0].tobytes() == orig[0].tobytes() and row[1] == orig[1]
    logs, ref, bad = [], [], []
    for n, (row, base) in enumerate(path["logs"]):
        st, p, mode = path["ref"][n]
        broken, inv, other = path["bad"][n]
        if when is not None and n > when:
            ans, _, pred, direct, blind, mode = valid[n]
            alternative = opposite[n][0]
            other = opposite[n][-1]
        else:
            pred = base
            direct = base["direct"]
            blind = base
            ans = alternative = p
            inv = p
            other = mode
        logs.append(
            (
                row,
                {
                    "memory": ans,
                    "direct": direct,
                    "analytic": base["analytic"],
                    "adjusted": pred["analytic"],
                    "honest": p,
                    "wrong": inv,
                    "ignore": blind["memory"],
                    "ignore_table": blind["analytic"],
                    "erased": pred["erased"],
                    "opposite": pred["opposite"],
                    "output_fixed": base["output_fixed"],
                },
            )
        )
        ref.append((st, ans, mode))
        bad.append((broken, alternative, other))
    evidence_loss = None
    if when is not None:
        x, y = evidence(path, path["bad"])
        evidence_loss = [
            round(-1e9 * float(np.log(average(v, x, y)))) for v in (w, 1.0, 0.0, 0.5)
        ]
    path.update(logs=logs, ref=ref, bad=bad, certified=0)
    report = m.grade(seed, k, kind, interrupt, path)
    if when is not None:
        follow = logs[when + 1 : when + 4]
        hits = {
            name: sum(int(row[4][rank(p[name])] == row[1].checked) for row, p in follow)
            for name in logs[0][1]
        }
        report["window"].update(loss=evidence_loss, hits=hits)
    return report


def batch(seed, idx, weights, model, w):
    params = j.h.fit(seed)
    return [
        trial(
            seed,
            k,
            u.KINDS[(idx + k) % 4],
            (idx + k) % 8 >= 4,
            params,
            weights,
            model,
            w,
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = b.reader(seeds[0] + 40000, weights)
    samples = collect(seeds[0] + 50000, weights, model)
    w = fit(samples)
    reports = [batch(s, i, weights, model, w) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights)
    return {"version": a.version(), "batches": reports, "fit": [len(samples), w]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
