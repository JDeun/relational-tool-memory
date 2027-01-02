"""Separate bit repair and source certainty on held and newly chosen requests."""

import json

import numpy as np
from rtm_repair_memodaydory_graylakehawk import action
from rtm_repair_memodaydory_hazelpineauk import Adjust
from rtm_repair_memodaydory_hazelpineauk import train as matched_train
from rtm_repair_memodaydory_meadowbeachlark import TURNS, certified, source, verify
from rtm_repair_memodaydory_olivecliffjay import (
    State,
    a,
    classify,
    damage,
    evaluate,
    initial,
    m,
    moments,
    prepare,
    q,
    release,
    routes,
    schedule,
    score,
    snapshot,
    transfer,
    transition,
    variant,
    votes,
    x,
)
from rtm_repair_memodaydory_riverfirtern import Blend

SEEDS = range(323101001, 323101009)
TAGS = ("memory", "adjust", "calibrated", "output", "neither", "external")


def train(first, coef, n=8):
    return matched_train(first, coef, n)


def reader(tag, p, ar, models):
    if tag in ("adjust", "calibrated"):
        return Adjust(p, ar, models[tag], "adjust")
    if tag == "external":
        return Blend(p, ar, models[tag])
    key, mode, ratio = routes()[tag]
    return State(p, ar, models["adjust"], models[key], mode, ratio)


def rebuild(tag, ar, coef, models, flag, trail):
    obj = reader(tag, initial(ar, coef, flag), ar, models)
    for row, mask, pack, *_ in trail:
        obj.see(row, mask, pack)
    return obj


def collect(seed, k, kind, interrupt, coef, flips, models, tag, policy):
    events = release(
        seed, k, kind, interrupt, x.truth(seed, k), seed, schedule(seed, k)
    )
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    fixed = moments(p)
    g = reader(tag, p, ar, models)
    entries, selected, prob = [], [], []
    nll = 0.0
    focus = tag == "memory" and policy == 2
    for t, event in enumerate(events):
        if t in (8, 16):
            clean = source(ar, flips)
            bank = [
                rebuild(tag, clean if j else ar, coef, models, j == 2, entries)
                for j in range(policy, 3)
            ]
            g = bank[0]
        elif t == 12:
            g = rebuild(tag, ar, coef, models, False, entries)
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        i = 0
        if t < 4:
            pred, _ = votes(fixed, masks, pre)
            i = q.rank(pred.max(2).sum(1))
        if t in TURNS:
            i = action(g.right if tag == "external" else g, masks, pre)
            selected.append(i)
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        if t < 4:
            _, fixed, _, _ = transition(fixed, row, mask, pack)
        y = g.see(row, mask, pack)
        answers = {"memory": y}
        for j in range(policy + 1, 3):
            answers[str(j)] = (
                bank[j - policy].see(row, mask, pack) if certified(t) else y
            )
        if policy == 0 and not any(flips):
            assert np.array_equal(y, answers["1"])
        snap = None
        if focus:
            snap = snapshot(g, y, g.h)
            prob.append(g.belief)
            nll -= float(np.log(g.evidence))
        entries.append((row, mask, pack, answers, snap))
    assert [entries[t][0][2] for t in TURNS] == selected
    return logs, entries, ar, prob, nll, selected


def run(seed, k, kind, interrupt, coef, flips, models):
    paths = []
    choices = {}
    selection = {}
    for tag in TAGS:
        for policy in (2, 1, 0):
            trial = collect(seed, k, kind, interrupt, coef, flips, models, tag, policy)
            if tag == "memory" and policy == 2:
                main = trial
            name = ("old_", "bits_", "")[policy] + tag
            choices[name] = trial[5]
            selection[name] = (len(paths), "memory")
            if policy == 0:
                selection["repair_" + tag] = (len(paths), "1")
                selection["held_" + tag] = (len(paths), "2")
            if policy == 1:
                selection["hold_" + tag] = (len(paths), "2")
            if policy < 2:
                assert trial[5][0] == choices[tag][0]
            if policy == 0 and not any(flips):
                b = paths[selection["bits_" + tag][0]][1]
                assert trial[5] == choices["bits_" + tag]
                assert all(
                    np.array_equal(left[3]["memory"], right[3]["memory"])
                    for left, right in zip(trial[1], b, strict=True)
                )
            paths.append(trial[:2])
    _, entries, ar, prob, nll, _ = main
    revised, error = verify(ar, flips, coef, models, entries)
    selection["direct"] = (0, "direct")
    out, rows = score(paths, selection)

    def part(ids):
        return q.a.summary([rows[t] for t in ids], tuple(selection))

    labels = schedule(seed, k)[3:23]
    out.update(
        choices=choices,
        accepted=part([t for t in range(20) if certified(t)]),
        first=part(range(8, 12)),
        withdrawn=part(range(12, 16)),
        again=part(range(16, 20)),
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=error,
        revised=revised,
        mixed=evaluate(prob, labels),
        after_first=evaluate(prob[1:], labels[1:]),
        first_id=evaluate(prob[:1], labels[:1]),
        cause=int(labels[0]),
        nll=nll,
    )
    return out


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    models, curves = train(first + 60000, fit[1])
    batches = [
        [
            run(
                first + i,
                k,
                q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                fit[1],
                damage(first + i, k, variant(first, k, i)),
                models,
            )
            for k in range(8)
        ]
        for i in range(8)
    ]
    return {
        "version": a.version(),
        "batches": batches,
        "fit": [v.tolist() for v in fit],
        "curves": curves,
        "weights": {k: w.tolist() for k, w in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
