"""A conditional exit can only improve decisions that are still open."""

import numpy as np

PLANS = ((16, 20, 22), (22, 25, 27))


def _record(good):
    hits = int(good.sum())
    by = good.sum(axis=1)
    return {
        "hits": hits,
        "pairs": int(good.reshape(32, 2).all(axis=1).sum()),
        "byScenario": by.tolist(),
        "omissions": (hits - by).tolist(),
    }


def _groups(mask, bits, truth, reference):
    good = bits == truth
    base = reference == truth
    return {
        "rows": int(mask.sum()),
        "correct": int((mask & good).sum()),
        "wrong": int((mask & ~good).sum()),
        "fixed": int((mask & good & ~base).sum()),
        "lost": int((mask & ~good & base).sum()),
    }


def propose(scores, plan):
    a, b, c = (scores[j] for j in plan)
    early = b["pair"]
    agreed = (early == a["pair"]) & (early == (b["individual"] > 0))
    stable = (np.sign(a["relation"]) == np.sign(b["relation"])).repeat(2, axis=1)
    return early, agreed, stable, c["pair"]


def _control_sheet(scores, base):
    controls = {"full": base}
    for j, heads in scores.items():
        controls[str(j) + "individual"] = heads["individual"] > 0
        controls[str(j) + "pair"] = heads["pair"]
    for plan in PLANS:
        early, agreed, _, late = propose(scores, plan)
        controls[str(plan[1]) + "continue"] = np.where(agreed, early, base)
        controls[str(plan[1]) + "late"] = np.where(agreed, early, late)
    return controls


def pair_cost(agreed, layout):
    pending = (~agreed).reshape(32, 2)[layout].sum(axis=2)
    active = (pending > 0).sum(axis=1) * 2
    single = int((pending == 1).sum())
    extra = int(2 * (active.sum() - pending.sum()))
    if extra != 2 * single:
        raise ArithmeticError("Partner work inconsistent")
    return {
        "pairRows": int(active.sum()),
        "byBatch": active.tolist(),
        "peakBatchRows": int(active.max()),
        "oneOpen": single,
        "extraRowLayers": extra,
    }


def screen(scores, base, y, layout):
    shape = (8, 8)
    if (
        any(x.shape != shape or x.dtype != np.bool_ for x in (base, y))
        or layout.shape != (8, 4)
        or not np.array_equal(np.sort(layout.ravel()), np.arange(32))
    ):
        raise ValueError("Invalid scenario design")
    controls = _control_sheet(scores, base)
    if any(x.shape != shape or x.dtype != np.bool_ for x in controls.values()):
        raise ValueError("Bad readout shape")
    direct = {k: _record(v == y) for k, v in controls.items()}
    best = max(v["hits"] for v in direct.values())
    best_out = np.max([v["omissions"] for v in direct.values()], axis=0)
    same = y[:, ::2] == y[:, 1::2]
    diag = {}
    for layer, s in scores.items():
        active = np.where(s["relation"] > 0, s["common"], s["difference"])
        diag[layer] = {
            "positiveIndividual": int((s["individual"] > 0).sum()),
            "positivePair": int(s["pair"].sum()),
            "relationHits": int(((s["relation"] > 0) == same).sum()),
            "sameFirstGivenTrueRelation": int(
                (((s["common"] > 0) == y[:, ::2]) & same).sum()
            ),
            "differentFirstGivenTrueRelation": int(
                (((s["difference"] > 0) == y[:, ::2]) & ~same).sum()
            ),
            "fallbackPairs": int(((s["relation"] == 0) | (active == 0)).sum()),
        }
    results = {}
    i, k = np.indices(shape)
    for plan in PLANS:
        j = plan[1]
        early, agreed, stable, late = propose(scores, plan)
        # Each row not committed gets a free correct answer. It is a strict
        # upper bound even if future writes may affect the subsequent layers.
        perfect = _record(~agreed | (early == y))
        room = perfect["hits"] - best
        gaps = np.array(perfect["omissions"]) - best_out
        pending = (~agreed).reshape(32, 2)[layout].sum(axis=(1, 2))
        if pending.sum() != np.count_nonzero(~agreed):
            raise ArithmeticError("Changed batch mapping")
        masks = {
            "sameSign": stable,
            "changedSign": ~stable,
            "closed": agreed,
            "open": ~agreed,
            "en": k % 4 < 2,
            "ko": k % 4 >= 2,
            "quantity": k < 4,
            "category": k >= 4,
            "equal": same.repeat(2, axis=1),
            "opposite": (~same).repeat(2, axis=1),
        }
        for b in range(8):
            masks[str(b)] = i == b
        for name, selector in (("closed", agreed), ("open", ~agreed)):
            masks[name + "Stable"] = selector & stable
            masks[name + "Changed"] = selector & ~stable
        groups = {k: _groups(m, early, y, base) for k, m in masks.items()}
        results[j] = {
            "layers": list(plan),
            "groups": groups,
            "nextOnOpen": _groups(~agreed, late, y, base),
            "upper": perfect,
            "pooledGap": room,
            "omissionGaps": gaps.tolist(),
            "open": int(pending.sum()),
            "pairRead": pair_cost(agreed, layout),
            "maxErrorsOnOpen": room - 1,
            "maxErrorsOutsideScenario": (gaps - 1).tolist(),
            "byBatch": pending.tolist(),
            "lowerRowLayers": 64 * (j + 1) + 2 * int(pending.sum()),
            "continuationPerRow": 49 - j,
            "replayPerRow": 52,
            "vacuous": not bool(agreed.any()),
            "passesBound": bool(room > 0 and gaps.min() > 0),
        }
    return {
        "direct": direct,
        "best": best,
        "bestOmissions": best_out.tolist(),
        "diagnostic": diag,
        "plans": results,
    }
