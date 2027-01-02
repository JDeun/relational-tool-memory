"""R6037. Integrate first and subsequent failures conditional on the shared physical role."""

from math import comb

import numpy as np
import rtm_blind_allocate_score as prev
import rtm_peer_plan as plan

d = plan.d
obs = plan.feed.obs
DEST = d.file(6037, "peer-score")
ARMS = plan.ARMS + ("first56", "strong68", "none80", "priority")
BUDGET = np.array([40] * 7 + [56, 68, 80])
DIRECT = (4, 5, 7, 8, 9, 10)
INTERNAL = (1, 2, 3, 7, 8, 9, 10)


def residual(n, budget):
    k = np.arange(n + 1)
    prob = np.array([comb(n, i) * 0.7**i * 0.3 ** (n - i) for i in range(n + 1)])
    np.testing.assert_allclose(prob.sum(), 1, atol=1e-12, rtol=0)
    return np.maximum(0, k - np.asarray(budget)[..., None]) @ prob


def verify_tools(v):
    # Verify the loop plus sender check in all four actual codecs. Only
    # failures need a second probe; a success is already known to be safe.
    bits, raw = v["bits"], v["raw"][..., 0]
    for f, state in np.ndindex(4, 4):
        failed = not bits[f, state, 3]
        repair = 1 if bits[f, state, 1] else 2
        if failed != (state in (1, 2)) or np.any(
            raw[f, state, repair if failed else 0]
        ):
            raise ValueError("Two-step repair mismatch")
        if failed and np.any(raw[f, state, 3 - repair] != (1 if f < 2 else 2)):
            raise ValueError("Wrong conversion cost")
    # The R6026 ignore-signal rule for low-penalty families rejects on AA/BB.
    np.testing.assert_array_equal(
        v["status"][:, 7, ..., :2, :],
        np.broadcast_to([1, 0, 0, 1], v["status"][:, 7, ..., :2, :].shape),
    )


def low_errors(v, h):
    hits = (h["past"] == h["truth"]).sum(-1)
    worlds = obs.perm() // 12
    switch = np.array(obs.WORLDS)[:, 0]
    # model, policy, condition, history, nominal role correctness, history-q
    low = np.zeros((2, 10, 3, 48, 2, 4))
    remaining = residual(8, 1)
    for ok, event, nominal in np.ndindex(2, 2, 2):
        m = (2 * ok - 1) * (2 * nominal - 1) * (hits - 8)
        idx = 8 * (8 + m[..., None]) + 2 * np.arange(4) + event
        chosen = np.stack([np.take(v["action"][i], idx[i], axis=-1) for i in range(2)])
        for flip in (0, 1):
            actual = nominal ^ flip
            q = plan.p.Q if actual == event else 1 - plan.p.Q
            first = np.stack([1 - q, q])
            # Conditional independence only after fixing the physical role.
            wrong = np.where(chosen == 2, 1 - q, q)
            per_group = (wrong * first[:, None, :]).sum(2) * remaining
            for c in range(3):
                prob = switch[worlds ^ int(c == 1)]
                if not flip:
                    prob = 1 - prob
                value = per_group if c != 2 else np.full_like(per_group, remaining / 2)
                low[:, :7, c, :, ok, :] += value * prob[:, None] / 4
    low[:, 7] = low[:, 5]
    low[:, 8] = np.where(np.isin(np.arange(4), [0, 3]), low[:, 5], 8 * 0.3)
    low[:, 9] = 8 * 0.3
    return low, hits


def calculate(v, h, priority):
    low, hits = low_errors(v, h)
    # Six groups of eight low-penalty records per q. Pooled high-penalty
    # targets are always held back if still unresolved.
    rejects = low.sum(-1) * 6 / 384
    hold = residual(192, BUDGET) / 384
    deferred = np.broadcast_to(hold[None, :, None, None, None], rejects.shape)
    rates = np.stack(
        [1 - rejects - deferred, rejects, np.zeros_like(rejects), deferred], -1
    )
    by_case = rates.mean(3)
    right = h["role"][:, 0, 16:] > 0
    items = np.stack(
        [np.take(by_case[i], right[i].astype(int), axis=2) for i in range(2)]
    )
    base = np.broadcast_to(priority["rates"][:, 9:10, :1, None, :], (2, 1, 3, 48, 4))
    items = np.concatenate([items, base], 1)
    np.testing.assert_allclose(items.sum(-1), 1, rtol=0, atol=1e-12)
    if np.any(items < -1e-12) or np.any(items[..., 2] > 1e-12):
        raise ValueError("Invalid or unsafe outcomes")
    pair = items @ prev.COST + 464 * 0.06 / 384
    mean = items.mean(-2)
    dd, se, keep = prev.s.compare(pair, mean, 2, DIRECT)
    di, si, unique = prev.s.compare(pair, mean, 0, INTERNAL)
    cost = pair.mean(-1)
    predict = (
        np.stack([cost[:, 6, 0] - cost[:, 5, 0], cost[:, 4, 0] - cost[:, 2, 0]], 1)
        >= 0.005
    )
    differing = (v["action"][:, 0] != v["action"][:, 2]).sum((1, 2))
    return {
        "low": low,
        "hits": hits,
        "defer": hold,
        "rates": mean,
        "pair": pair,
        "cost": cost,
        "directGap": dd,
        "directSE": se,
        "keep": keep,
        "internalGap": di,
        "internalSE": si,
        "unique": unique,
        "prediction": predict,
        "different": differing,
    }


def report():
    v = d.io.load(plan.DEST, d.PINS[6036])
    for k, z in plan.report()[1].items():
        np.testing.assert_array_equal(z, v[k])
    h = d.io.load(obs.DEST, d.PINS[6022])
    saved = d.io.load(prev.s.DEST, d.PINS[6027])
    for k, x in prev.s.table().items():
        np.testing.assert_array_equal(saved[k], x)
    verify_tools(saved)
    priority = d.io.load(prev.DEST, d.PINS[6030])
    z = calculate(v, h, priority)
    return {
        "run": 6037,
        "registration": plan.feed.REG,
        "models": d.feed.MODELS,
        "arms": ARMS,
        "sources": [d.PINS[n] for n in (6022, 6027, 6030, 6036)],
        "candidate": bool(z["keep"].all()),
        "unique": bool(z["unique"].all()),
        "layout": "Pair: model, policy, stable/swap/broken, role pair. Rates: final axis exact/rejected/silent/deferred. Low: rejected per group by model, non-priority arm, condition, calibration draw, nominal correctness, q.",
    }, z


if __name__ == "__main__":
    d.io.save(DEST, *report())
