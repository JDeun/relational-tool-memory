"""Confirm the selector-reader crossing with a fixed acquired stream."""

import json

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as a

SEEDS = range(332101001, 332101009)


PATHS = a.PATHS | {"neither": a.r.routes()["neither"]}


def intervention(p, ar, models, entries, t):
    names = (
        "erase_once",
        "erase_future",
        "erase_after",
        "erase_next_once",
        "reverse_once",
    )
    w, mode, ratio = PATHS["memory"]
    bank = {
        k: a.r.State(p, ar, models["adjust"], models[w], mode, ratio) for k in names
    }
    for j, e in enumerate(entries):
        for k, g in bank.items():
            if t >= 0 and j == t:
                if k in ("erase_once", "erase_future"):
                    g.h.fill(0)
                if k == "reverse_once":
                    g.h *= -1
            if t >= 0 and j > t and k in ("erase_future", "erase_after"):
                g.h.fill(0)
            if t >= 0 and j == t + 1 and k == "erase_next_once":
                g.h.fill(0)
            y = g.see(*e[:3])
            if t < 0 or j < t or (j == t and k in ("erase_next_once", "erase_after")):
                assert np.array_equal(y, e[3]["memory"])
            e[3][k] = y


def trial(ar, p, models, baseline, checks, details, selector, transform=None):
    stream = list(baseline)
    t = -1
    if details:
        t, _actions, pred, _values, _mass = details
        bit, stream[t] = checks[selector]
        if transform is not None:
            stream[t] = transform(stream[t], baseline[t])
    entries, control = a.play(ar, p, models, stream, selector == "calculator")
    if selector == "calculator":
        w, mode, ratio = PATHS["neither"]
        g = a.r.State(p, ar, models["adjust"], models[w], mode, ratio)
        for e in entries:
            e[3]["neither"] = g.see(*e[:3])
    if details and transform is None:
        assert abs(entries[t][3][selector] - pred[selector][0][bit][1]).max() < 1e-10
    return entries, control


def run(
    seed,
    k,
    kind,
    interrupt,
    coef,
    flips,
    models,
    select=a.choose,
    allow=a.surprise,
    transform=None,
    observer=None,
    acquire=a.observations,
    **kw,
):
    pattern, ar, logs, p, base, checks, details = acquire(
        seed, k, kind, interrupt, coef, flips, models, select, allow
    )
    t, actions, _forecasts, _values, _mass = details or (
        -1,
        {key: -1 for key in a.PICKS},
        {},
        {},
        None,
    )
    seq, control = trial(ar, p, models, base, checks, details, "calculator", transform)
    secondary, _ = trial(ar, p, models, base, checks, details, "memory", transform)
    skip, _ = a.play(ar, p, models, base, False)
    for j, (e, f, b) in enumerate(zip(seq, secondary, skip, strict=True)):
        for key in a.READERS:
            if j < t or actions["calculator"] == actions["memory"]:
                assert np.array_equal(e[3][key], f[3][key])
            if j < t or t < 0:
                assert np.array_equal(e[3][key], b[3][key])
            e[3]["other_" + key] = f[3][key]
            e[3]["skip_" + key] = b[3][key]
    intervention(p, ar, models, seq, t)
    revised = a.restoration(ar, flips, coef, models, seq)
    error = a.duplicate(p, ar, seq, models, a.PATHS, a.r.forward)
    detail = observer(ar, p, models, base, seq, t, control) if observer else {}
    routes = {tag: (0, tag) for tag in seq[0][3]}
    out, rows = a.score([(logs, seq)], routes)
    windows = {
        "before": rows if t < 0 else rows[:t],
        "at": rows[t : t + 1] if t >= 0 else [],
        "next4": rows[t + 1 : t + 5] if t >= 0 else [],
        "later": rows[t + 1 :] if t >= 0 else [],
        "after": rows[t:] if t >= 0 else [],
    }
    for tag, part in windows.items():
        out[tag] = a.q.a.summary(part, tuple(routes)) if part else None
    out.update(
        detail=detail,
        gain=[g for g, _ in control],
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=a.classify(flips),
        pivot=t,
        actions=actions,
        error=error,
        revised=revised,
    )
    out["cause"] = a.evaluate([v[1] for v in control][1:], pattern[4:23])
    out["_pending"] = a.pending(p, ar, seq)
    return out


def study(seeds):
    return a.model.study(
        seeds,
        train=a.r.train,
        run=run,
        paths_fn=lambda: PATHS,
        cls=a.r.State,
        execute=a.r.forward,
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
