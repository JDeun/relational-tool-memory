"""Cross transported hypotheses and hidden memory after the same recheck."""

import json
from copy import deepcopy
from itertools import product

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as a
import rtm_repair_memodaydory_morningcovewren as b
import rtm_repair_memodaydory_saltbirchjay as e

SEEDS = range(334101001, 334101009)
CHOICE = np.array(list(product((0, 1), repeat=9)))
# Both signals are computed with fitted models on the same train-only block.
PATHS = e.PATHS | {
    "widen_only": ("gated", "scalar", 1.0),
    "widen_proxy": ("newcalc", "proxy", 1.0),
    "fit_only": ("wide_gated", "original_scalar", 1.0),
    "fit_proxy": ("wide_newcalc", "original_proxy", 1.0),
    "old_disable": ("gated", "original_stateless", 1.0),
    "old_nofeed": ("gated", "original_scalar", 0.0),
    "old_neither": ("gated", "original_stateless", 0.0),
}


def fresh(tag, p, ar, models):
    w, mode, ratio = PATHS[tag]
    return e.State(p, ar, models["adjust"], models[w], mode, ratio)


def two_sources(ref, second, obs):
    # Hold the first predicted distribution fixed. Work on copies so that
    # reading the comparison cannot alter either subsequent transition.
    assert ref.history == second.history
    row, mask, pack = obs
    joint = ref.p * b.like(row, mask)[None]
    features = a.encode(
        joint / joint.sum(), ref.p.sum((1, 2, 3)), joint.sum(), pack[2], mask
    )
    _, _, p, C = features

    def read(h):
        u = deepcopy(ref)
        u.h = h.copy()
        return u.read(features)

    y, _, s0 = read(ref.h)
    y1, _, s1 = read(second.h)
    scores = np.stack((s0, s1))
    weight = p[None] * np.exp(scores - scores.max())
    direct = weight[CHOICE, np.arange(9)]
    k = a.q.rank(y)
    worst = float("inf")
    error = 0.0
    for j in range(4):
        if k == j:
            continue
        d = C[:, k] - C[:, j]
        v, pos = b.minimum(weight, d)
        exhaustive = float(np.min((direct @ d) / direct.sum(1)))
        error = max(error, abs(v - exhaustive))
        if v < worst:
            worst, rival, locations = v, j, pos
    witness, _, s = read(np.where(locations[:, None] == 0, ref.h, second.h))
    error = max(
        error,
        abs(witness[k] - witness[rival] - worst),
        float(abs(s - scores[locations, np.arange(9)]).max()),
    )
    assert error < 1e-10
    change = a.q.rank(y1) != k
    if worst > b.SLACK:
        assert not change and a.q.rank(witness) == k
    if worst < -b.SLACK:
        assert a.q.rank(witness) != k
    return [float(worst), int(change), float(error), float(abs(y - y1).max())], y, y1


def crossing(seq, t, tag, p, ar, models):
    # For t and earlier, both hybrids have identical readouts to their
    # p donors. Only the suffix t+1..19 is counted for mediation.
    alive = fresh(tag, p, ar, models)
    absent = fresh(tag, p, ar, models)
    tagbase = tag + "_"
    x = {"envelope": []}
    swap_h = swap_p = None
    check = fresh(tag, p, ar, models)
    for j, record in enumerate(seq):
        obs, answer = record[:3], record[3]
        if j == t:
            assert np.array_equal(alive.p, absent.p) and np.array_equal(
                alive.h, absent.h
            )
            x["before"] = float(abs(alive.h).max())
            absent.h.fill(0)
        if t >= 0 and j > t:
            if j == t + 1:
                z0, y00, y01 = two_sources(alive, absent, obs)
                z1, y11, y10 = two_sources(absent, alive, obs)
                x["envelope"] = [z0, z1]
            assert swap_h is not None and swap_p is not None
            v01 = swap_h.see(*obs)
            v10 = swap_p.see(*obs)
        v00 = alive.see(*obs)
        v11 = absent.see(*obs)
        if j == t:
            check.h = np.zeros_like(check.h)
        assert a.snapshot(check, check.see(*obs), check.h) == a.snapshot(
            absent, v11, absent.h
        )
        assert np.array_equal(v00, answer[tag])
        if tag == "memory":
            assert a.snapshot(alive, v00, alive.h) == record[4]
        if tag == "memory":
            assert np.array_equal(v11, answer["erase_once"])
        if t < 0 or j < t:
            assert a.snapshot(alive, v00, alive.h) == a.snapshot(absent, v11, absent.h)
        if j == t:
            assert alive.history == absent.history and alive.gain == absent.gain
            assert alive.ratio == absent.ratio and alive.evidence == absent.evidence
            x["gain"] = float(alive.gain)
            x["distance"] = [
                float(abs(alive.p - absent.p).max()),
                float(abs(alive.h - absent.h).max()),
            ]
            swap_h, swap_p = deepcopy(alive), deepcopy(absent)
            swap_h.h, swap_p.h = absent.h.copy(), alive.h.copy()
            if alive.gain == 0:
                assert np.array_equal(v00, v11) and np.array_equal(alive.p, absent.p)
        if t < 0 or j <= t:
            v01, v10 = v00, v11
        if t >= 0 and j == t + 1:
            for pred, expected in zip(
                (v00, v01, v10, v11), (y00, y01, y10, y11), strict=True
            ):
                assert np.array_equal(pred, expected)
        answer[tagbase + "swap_h"] = v01
        answer[tagbase + "swap_p"] = v10
        answer[tagbase + "once"] = v11
    return x


def effects(later, tag):
    # Here 0=kept and 1=removed. These are sums over exactly the same suffix.
    if later is None:
        return None
    keys = (tag, tag + "_swap_h", tag + "_swap_p", tag + "_once")

    def split(values):
        y00, y01, y10, y11 = values
        ip = y01 - y11
        ih = y10 - y11
        both = y00 - y01 - y10 + y11
        total = y00 - y11
        assert total == ip + ih + both
        p2 = 2 * ip + both
        h2 = 2 * ih + both
        assert 2 * total == p2 + h2
        return [int(q) for q in (total, ip, ih, both, p2, h2)]

    return [split([later["scores"][k][j] for k in keys]) for j in range(3)] + [
        split([-later["diag"]["brier_" + k] for k in keys])
    ]


def enrich(seq, t, p, ar, models):
    return {k: crossing(seq, t, k, p, ar, models) for k in ("memory", "original")}


def finish(out):
    for k in ("memory", "original"):
        out["detail"][k]["decomposition"] = effects(out["later"], k)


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
    inspector=enrich,
    finalize=finish,
    **kw,
):
    pattern, ar, logs, p, base, checks, details = a.observations(
        seed, k, kind, interrupt, coef, flips, models, select, allow
    )
    t, actions = details[:2] if details else (-1, {k: -1 for k in a.PICKS})
    seq, control = e.trial(ar, p, models, base, checks, details, "calculator")
    secondary, _ = e.trial(ar, p, models, base, checks, details, "memory")
    skip, _ = e.play(ar, p, models, base, False)
    more = {tag: fresh(tag, p, ar, models) for tag in PATHS if tag not in e.PATHS}
    for j, (entry, f, missing) in enumerate(zip(seq, secondary, skip, strict=True)):
        for tag, g in more.items():
            entry[3][tag] = g.see(*entry[:3])
        for key in a.READERS:
            if j < t or actions["calculator"] == actions["memory"]:
                assert np.array_equal(entry[3][key], f[3][key])
            if j < t or t < 0:
                assert np.array_equal(entry[3][key], missing[3][key])
            entry[3]["other_" + key] = f[3][key]
            entry[3]["skip_" + key] = missing[3][key]
    e.intervention(p, ar, models, seq, t)
    revised = e.restoration(ar, flips, coef, models, seq)
    error = a.duplicate(p, ar, seq, models, PATHS, e.forward)
    detail = inspector(seq, t, p, ar, models)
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
    finalize(out)
    return out


def study(seeds):
    return a.model.study(
        seeds,
        train=e.train,
        run=run,
        paths_fn=lambda: PATHS,
        cls=e.State,
        execute=e.forward,
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
