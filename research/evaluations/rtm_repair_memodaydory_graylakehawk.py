"""Three sequential decisions with an independently trained open-loop control."""

import itertools
import json

import numpy as np
from rtm_repair_memodaydory_lilacbirchfinch import Adjust, Exact
from rtm_repair_memodaydory_olivecliffjay import (
    State,
    a,
    classify,
    damage,
    duplicate,
    evaluate,
    forward,
    initial,
    m,
    moments,
    prepare,
    q,
    recover,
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
from rtm_repair_memodaydory_olivecliffjay import (
    train as base_train,
)
from rtm_repair_memodaydory_willowcoastrobin import own

SEEDS = range(321101001, 321101009)
TURNS = (4, 8, 12)
FIXED = tuple(itertools.product((0, 2), repeat=3))
READERS = ("memory", "disable", "nofeed", "neither", "output", "adjust", "joint")


def reader(tag, p, ar, models):
    if tag in ("chosen", "adjust"):
        return Adjust(p, ar, models["adjust"], "adjust")
    if tag == "joint":
        return Exact(p, ar, models["joint"])
    w, mode, ratio = routes()[tag]
    return State(p, ar, models["adjust"], models[w], mode, ratio)


def action(g, masks, pre):
    tab, _ = votes(moments(g.p.sum(0)), masks, pre)
    values = tab.max(2).sum(1)
    return 2 * int(values[2] - values[0] > 1e-12)


def collect(
    seed, k, kind, interrupt, coef, flips, models, tag, plan=None, controls=False
):
    events = release(
        seed, k, kind, interrupt, x.truth(seed, k), seed, schedule(seed, k)
    )
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    g = reader(tag, p, ar, models)
    other = {key: reader(key, p, ar, models) for key in READERS[1:]} if controls else {}
    fixed = moments(p)
    entries = []
    selected = []
    prob = []
    nll = 0.0
    for t, event in enumerate(events):
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        i = 0
        if t < 4:
            pred, _ = votes(fixed, masks, pre)
            i = q.rank(pred.max(2).sum(1))
        if t in TURNS:
            i = action(g, masks, pre) if plan is None else plan[len(selected)]
            selected.append(i)
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        if t < 4:
            _, fixed, _, _ = transition(fixed, row, mask, pack)
        y = g.see(row, mask, pack)
        answers = {"memory": y}
        for key, ref in other.items():
            answers[key] = ref.see(row, mask, pack)
        snap = None
        if tag == "memory":
            snap = snapshot(g, y, g.h)
            prob.append(g.belief)
            nll -= float(np.log(g.evidence))
        entries.append((row, mask, pack, answers, snap))
    assert tuple(selected) in FIXED and [entries[t][0][2] for t in TURNS] == selected
    return logs, entries, ar, prob, nll, selected


def learn_plan(first, coef, models, n):
    records = []
    ("memory", *[f"v{j}" for j in range(1, 8)])
    for i in range(n):
        for k in range(8):
            seed = first + i
            args = (
                seed,
                k,
                q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                coef,
                damage(seed, k, variant(first, k, i)),
                models,
            )
            paths = [collect(*args, "chosen", choice)[:2] for choice in FIXED]
            own.grade(
                [logs + [(r[0], r[3]) for r in entries] for logs, entries in paths]
            )
            hits = []
            for _, entries in paths:
                hits.append(
                    sum(
                        int(e[0][4][q.rank(e[3]["memory"])] == e[0][1].checked)
                        for e in entries[4:]
                    )
                )
            records.append(hits)
    values = np.array(records)
    best = int(values.sum(0).argmax())
    return {
        "best": best,
        "raw": records,
        "gain": int(values.max(1).sum() - values.sum(0)[best]),
    }


def train(first, coef, n=8):
    models, curves = base_train(first, coef, n)
    curves["plans"] = learn_plan(first + 10000, coef, models, n)
    models["plan"] = np.array(FIXED[curves["plans"]["best"]])
    return models, curves


def run(seed, k, kind, interrupt, coef, flips, models, dev=False):
    names = ("memory", "adjust") if dev else (*READERS, "chosen")
    paths = []
    choices = {}
    selection = {}
    for j, tag in enumerate(names):
        plan = tuple(models["plan"].tolist()) if tag == "chosen" else None
        trial = collect(
            seed,
            k,
            kind,
            interrupt,
            coef,
            flips,
            models,
            tag,
            plan,
            tag == "memory" and not dev,
        )
        if j == 0:
            main = trial
        selection[tag] = (j, "memory")
        paths.append(trial[:2])
        choices[tag] = trial[5]
    _, entries, ar, prob, nll, _ = main
    p = initial(ar, coef)
    error = duplicate(p, ar, entries, models, routes(), forward)
    selection["direct"] = (0, "direct")
    if not dev:
        for tag in READERS[1:]:
            selection["same_" + tag] = (0, tag)
    out, rows = score(paths, selection)
    active = q.a.summary(rows[4:], tuple(selection))
    if dev:
        return active
    out.update(
        choices=choices,
        active=active,
        interventions=q.a.summary([rows[t] for t in TURNS], tuple(selection)),
        rest=q.a.summary(
            [rows[t] for t in range(4, 20) if t not in TURNS], tuple(selection)
        ),
    )
    labels = schedule(seed, k)[3:23]
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = recover(clean, coef, models, True, entries, routes(), State)
    assert before == recover(
        ar, coef, models, False, entries, routes(), State
    ) and good == recover(clean, coef, models, True, entries, routes(), State)
    changes = sum(
        q.rank(np.frombuffer(u[1])) != q.rank(np.frombuffer(v[1]))
        for u, v in zip(before, good, strict=True)
    )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=error,
        revised=changes,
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
    start = first + 80000
    dev = [
        [
            run(
                start + i,
                k,
                q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                fit[1],
                damage(start + i, k, variant(start, k, i)),
                models,
                True,
            )
            for k in range(8)
        ]
        for i in range(8)
    ]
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
        "dev": dev,
        "batches": batches,
        "fit": [v.tolist() for v in fit],
        "curves": curves,
        "weights": {k: w.tolist() for k, w in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
