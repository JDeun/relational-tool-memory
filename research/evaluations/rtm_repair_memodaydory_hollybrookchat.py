"""Use a learned conditional answer model to choose a real diagnostic action."""

import json

import numpy as np
import rtm_repair_memodaydory_silverbloomheron as b
import torch
from rtm_repair_memodaydory_dewstonejay import a, g, j, l, rank
from rtm_repair_memodaydory_silverbloomheron import u

SEEDS = range(270501001, 270501005)


def choose(known, probs, gm, weight, early, forward, external):
    # Construct model features for the two possible response classes. No endpoint here.
    batch = [u.features(entry, gm) for entry in known]
    x, p = map(np.stack, zip(*batch, strict=True))
    f = u.predict(x, p, weight, early, forward)

    def value(logits):
        w = np.exp(logits - logits.max(1, keepdims=True))
        return (probs * (w.max(1) / w.sum(1)).reshape(3, 2)).sum(1)

    scores = value(f)
    if early:
        direct = value(external(x, p, weight))
        assert np.max(abs(scores - direct)) < 1e-10 and rank(scores) == rank(direct)
    return rank(scores)


def pull(event, laws, gm, weights, arm, forward, external):
    board, scout, service, bits, mask = event
    old = l.h.m.recover(board.history)
    x = l.h.m.decode(scout, service.first("same", True)) ^ int(old[scout.cell])
    tabs = j.menu(laws, board, scout, x, mask)
    out, pool = l.h.output_map(board)
    full = j.votes(tabs, pool, gm)
    if arm == "analytic":
        i = rank(full.max(-1).sum(1))
    else:
        possible = [
            u.visible((board, None, i, None, out, pool, bits[i], (x, y)), scout, mask)
            for i in range(3)
            for y in (0, 1)
        ]
        i = choose(
            possible,
            full.sum(-1),
            gm,
            weights[int(arm == "late")],
            arm == "memory",
            forward,
            external,
        )
    q = board.options[i]
    y = l.h.m.decode(q, service.second("same", i)) ^ int(old[q.cell])
    row = (board, service, i, tabs[:, i, y].sum(-1), out, pool, bits[i], (x, y))
    return row, u.visible(row, scout, mask), full


def live(seed, k, pattern, params, weights, arm, forward=b.shared, external=b.external):
    laws, start, coef = j.prepare(params, k % 2)
    state = other = start
    base = j.marginal(start)
    rows = []
    trace = []
    signs = []
    ref = []
    rng = a.stream(seed, 99, k)
    for event in u.release(seed, k, pattern):
        gm = j.marginal(state)
        row, known, full = pull(event, laws, gm, weights, arm, forward, external)
        i = row[2]
        x, y = row[7]
        exact = full[i, y, :4] / full[i, y].sum()
        if arm == "memory":
            preds = u.read(
                known, gm, base, rng.permutation(4), weights, forward, external
            )
            preds["analytic_reader"] = exact
            assert rank(preds["direct"]) == rank(preds["memory"])
            explicit = np.stack(
                [g.menu(law, row[0], event[1].cell, x, event[4]) for law in laws]
            )
            outside = j.votes(explicit, row[5], j.marginal(other), True)
            assert np.max(abs(outside - full)) < 1e-11
            trace.append((row, known))
        else:
            obs, rel = u.features(known, gm)
            early = u.distribution(
                u.predict(obs, rel, weights[0], True, forward), known[2]
            )
            if arm == "late":
                preds = {
                    "policy_late": u.distribution(
                        u.predict(obs, rel, weights[1], False, forward), known[2]
                    ),
                    "early_on_late": early,
                }
            else:
                preds = {"analytic": exact, "early_on_table": early}
        signs.append(row[6])
        state = j.update(state, row[3], signs, coef)
        if arm == "memory":
            other = j.update(other, explicit[:, i, y].sum(2), signs, coef, "direct")
            assert np.abs(state - other).sum() < 2e-11
            ref.append((state, preds["memory"]))
        rows.append((row, preds))
    if arm == "memory":
        return rows, u.restore(trace, start, coef, weights, ref, forward)
    return rows, None


def score(seed, k, pattern, logs, bad):
    assert all(
        len(rows) == 24 and all(not row[1].done for row, _ in rows) for rows in logs
    )
    items = []
    arms = [key for rows in logs for key in rows[0][1]]
    assert len(set(arms)) == len(arms)
    for n, frames in enumerate(zip(*logs, strict=True)):
        hits, choices, answers, stats = {}, {}, {}, {}
        for row, preds in frames:
            _, service, i, _, out, _, _, _ = row
            assert len(service.calls) == 1 and len(service.calls["same"]) == 2
            guess = {key: out[rank(vals)] for key, vals in preds.items()}
            result = service.grade({**guess, **dict(enumerate(out))})
            hits.update({name: result[name] for name in preds})
            answers.update(guess)
            choices.update(dict.fromkeys(preds, i))
            target = np.eye(4)[out.index(service.checked)]
            stats.update(
                {
                    "brier_" + key: round(1e9 * float(np.sum((p - target) ** 2)))
                    for key, p in preds.items()
                }
            )
        assert len({row[1].checked for row, _ in frames}) == 1
        assert all(row[0] == frames[0][0][0] for row, _ in frames)
        stats.update(
            revision=int(n in (6, 12, 18)),
            changed=int(
                n in (6, 12, 18) and rank(bad[n][1]) != rank(frames[0][1]["memory"])
            ),
        )
        items.append((hits, choices, answers, stats))

    def part(rows):
        return a.summary(rows, arms)

    start, finish = u.edges(seed, k)
    report = part(items)
    report.update(
        kind=pattern,
        first=part(items[:start]),
        middle=part(items[start:finish]),
        last=part(items[finish:]),
        early=part(items[finish : finish + 4]),
    )
    return report


def trial(seed, k, pattern, params, weights, **options):
    paths = [
        live(seed, k, pattern, params, weights, arm, **options)
        for arm in ("memory", "late", "analytic")
    ]
    return score(seed, k, pattern, [t[0] for t in paths], paths[0][1])


def batch(seed, idx):
    params, data = u.teach(seed)
    init = b.narrow(u.start(seed))
    weights = [u.fit(data, init, early, b.shared) for early in (True, False)]
    return [trial(seed, k, u.KINDS[(idx + k) % 4], params, weights) for k in range(8)]


def study(seeds):
    return {
        "version": a.version(),
        "torch": str(torch.__version__),
        "batches": [batch(s, idx) for idx, s in enumerate(seeds)],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
