"""Test locked policies in separate services with exactly one directional treatment each."""

import json

import numpy as np
import rtm_repair_memodaydory_dawnmeadowauk as m
from rtm_repair_memodaydory_dawnmeadowauk import a, b, f, j, rank, u

SEEDS = range(276301001, 276301009)


def develop(first, weights, model, n=16):
    training = []
    for idx, seed in enumerate(range(first, first + n)):
        params = j.h.fit(seed)
        for k in range(8):
            kind = u.KINDS[(idx + k) % 4]
            interrupt = (idx + k) % 8 >= 4
            path = m.live(
                seed, k, kind, interrupt, params, weights, model, verify=False
            )
            window = m.grade(seed, k, kind, interrupt, path)["window"]
            if window is not None:
                hits = np.array(window["slots"])[1:, :3]
                training.append((path["x"], window["arm"], hits))
    return training


def regress(x, y):
    return np.linalg.solve(x.T @ x + 8 * np.eye(x.shape[1]), x.T @ y)


def fit(rows):
    x, arm, hits = map(np.stack, zip(*rows, strict=True))
    assert set(arm) == {0, 1}
    target = 2 * (2 * arm[:, None] - 1) * (hits.mean(1) - np.array([2 / 3, 2 / 3, 0.5]))
    return regress(x, target), regress(x[:, :4], target)


def choose(x, base, fit):
    full, plain = fit
    v = x @ full
    return {
        "main": int(v[0] > 0),
        "rival": int(v[1] > 0),
        "plain": int((x[:4] @ plain)[0] > 0),
        "confidence": int(x[7] > 0),
        "mode": int(v[2] > 0),
        "keep": base,
    }


def arms(choices):
    return {
        "memory": ("main", "memory"),
        "direct": ("main", "direct"),
        "analytic": ("keep", "analytic"),
        "learned_table": ("rival", "analytic"),
        "fixed_reader": ("keep", "memory"),
        "table_here": ("main", "analytic"),
        "reverse": ("reverse", "memory"),
        "plain": ("plain", "memory"),
        "confidence": ("confidence", "memory"),
        "mode_rule": ("mode", "memory"),
        "erased": ("main", "erased"),
        "opposite": ("main", "opposite"),
        "output_fixed": ("keep", "output_fixed"),
        "table_fit": ("keep", "table_fit"),
    }


def compare(seed, k, kind, interrupt, params, weights, model, fit, rule=choose):
    locked = {}

    def policy(x, base):
        assert not locked
        locked.update(rule(x, base, fit))
        locked["reverse"] = 1 - locked["main"]
        return locked["main"]

    def alternative(x, base):
        assert locked["keep"] == base and np.array_equal(x, left["x"])
        return locked["reverse"]

    args = seed, k, kind, interrupt, params, weights, model
    left = m.live(*args, policy=policy)
    right = m.live(*args, policy=alternative, verify=False)
    when = left["when"]
    assert when == right["when"]
    if when is not None:
        assert left["chosen"] != right["chosen"]
        assert left["logs"][when][0][7] == right["logs"][when][0][7]
        assert np.array_equal(
            left["logs"][when][1]["memory"], right["logs"][when][1]["memory"]
        )
    assert all(not row[1].done for path in (left, right) for row, _ in path["logs"])
    first = m.grade(seed, k, kind, interrupt, left)
    m.grade(seed, k, kind, interrupt, right)
    paths = [left, right]
    truth = [path["audit"].read() for path in paths]
    table = arms(locked)
    branch = {
        key: int(when is not None and locked[tag] != left["chosen"])
        for key, (tag, _) in table.items()
    }
    items = []
    immediate, leads = [], []
    for n in range(24):
        frames = [path["logs"][n] for path in paths]
        assert frames[0][0][0] == frames[1][0][0]
        target = frames[0][0][1].checked
        assert frames[1][0][1].checked == target
        if when is None or n <= when:
            assert truth[0][n] == truth[1][n]
            assert np.array_equal(frames[0][1]["memory"], frames[1][1]["memory"])
        if when is not None and 1 <= n - when <= 3:
            leads.append(
                [
                    int(truth[0][n] != truth[1][n]),
                    int(frames[0][0][7] != frames[1][0][7]),
                    int(rank(frames[0][1]["memory"]) != rank(frames[1][1]["memory"])),
                ]
            )
        hits, actions, out, stats = {}, {}, {}, {}
        for key, (_, reader) in table.items():
            row, probs = frames[branch[key]]
            pr = probs[reader]
            guess = row[4][rank(pr)]
            hits[key] = [int(x == y) for x, y in zip(guess, target, strict=True)]
            actions[key] = row[2]
            out[key] = guess
            stats["brier_" + key] = round(
                1e9 * float(((pr - np.eye(4)[row[4].index(target)]) ** 2).sum())
            )
        stats.update(
            revision=int(n in (6, 12, 18)),
            changed=int(
                n in (6, 12, 18) and rank(left["bad"][n][1]) != rank(left["ref"][n][1])
            ),
        )
        items.append((hits, actions, out, stats))
        if when is not None and n == when:
            immediate.append(out["memory"] == out["reverse"])

    def part(sub):
        return a.summary(sub, tuple(table))

    edge, last = u.edges(seed, k)
    report = part(items)
    report.update(
        kind=kind,
        first=part(items[:edge]),
        middle=part(items[edge:last]),
        last=part(items[last:]),
        early=part(items[last : last + 4]),
        interrupt=interrupt,
        certified=first["certified"],
        damaged_answers=first["damaged_answers"],
        window=first["window"],
    )
    assert report["scores"]["memory"] == first["scores"]["memory"]
    if when is not None:
        assert immediate == [True] and len(leads) == 3
        report["window"].update(
            choice=locked,
            leads=leads,
            follow=part(items[when + 1 : when + 4])["scores"],
            late=part(items[when + 4 :])["scores"] if when + 4 < 24 else None,
        )
    return report


def batch(seed, idx, weights, model, fit):
    params = j.h.fit(seed)
    return [
        compare(
            seed,
            k,
            u.KINDS[(idx + k) % 4],
            (idx + k) % 8 >= 4,
            params,
            weights,
            model,
            fit,
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = b.reader(seeds[0] + 40000, weights)
    train = develop(seeds[0] + 50000, weights, model)
    coeff = fit(train)
    reports = [batch(s, i, weights, model, coeff) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights)
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [len(train), sum(x[1] for x in train)],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
