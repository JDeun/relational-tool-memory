"""R5967. Execute exactly one precommitted repair per scenario after one observation."""

import numpy as np
import rtm_dispatch_decision as d
import rtm_dispatch_score as actual

p = d.policy
DEST = d.file(5967, "decision-score")
WORLDS = ("aligned", "reversal", "reset")
CONTROLS = (3, 4, 5, 6)


def weights(q):
    z = np.stack((q, 1 - q, np.full_like(q, 0.5)))
    # The side mentioned first in each held-out pair is sender, i.e. BA.
    frac = np.where(np.arange(48) % 2 == 0, z[..., None], 1 - z[..., None])
    return p.states(frac)


def execute(choice):
    if choice.shape != (2, 9, 4, 48, 4, 3) or choice.min() < 0 or choice.max() > 3:
        raise ValueError("Frozen decisions required")
    shape = (*choice.shape[:-1], 4)
    bit, action, status, calls = np.empty((4, *shape), dtype=np.int8)
    receipts = []
    for idx in np.ndindex(shape):
        _, _, _, item, family, state = idx
        name = p.p.FAMILIES[family]
        k, no, yes = choice[idx[:-1]]
        bit[idx] = actual.inspect(name, state, k)
        a = yes if bit[idx] else no
        action[idx] = a
        # One fresh record for this episode, distinct from probe 0. Same
        # record in both phrasings and across arms. No repair retry.
        y, c, detail = actual.execute(name, state, 1 + item // 2, a)
        status[idx] = y
        calls[idx] = c + 2 * int(k != 0)
        receipts.append(detail)
    return {
        "bit": bit,
        "action": action,
        "status": status,
        "calls": calls,
        "receipts": np.asarray(receipts).reshape(shape),
    }


def integrate(values, mass):
    # Keep both notices together for standard errors.
    result = np.einsum("mahifs,whis->mawi", values, mass) / 16
    return result.reshape(2, 9, 3, 24, 2).mean(-1)


def compare(pair, rates):
    diff = pair - pair[:, :1]
    delta = diff.mean(-1)
    se = diff.std(-1, ddof=1) / np.sqrt(24)
    primary = (
        (delta[:, :, 0] >= 0.005)
        & (delta[:, :, 0] > 2 * se[:, :, 0])
        & (rates[:, :, 0, 2] >= rates[:, :1, 0, 2] - 1e-12)
    )
    robust = (delta[:, :, 1:] >= -0.005 - 1e-12).all(-1)
    keep = (primary & robust)[:, CONTROLS].all(-1)
    pred = np.stack((delta[:, 7, 0] >= 0.02, delta[:, 8, 1] < 0), axis=-1)
    return {
        "delta": delta,
        "se": se,
        "primary": primary,
        "robust": robust,
        "keep": keep,
        "prediction": pred,
    }


def compute(v):
    index = np.argsort(d.feed.shuffle())[56:]
    choice = v["decisions"][:, :, :, index]
    obs = execute(choice)
    mass = weights(v["q"])
    status = obs["status"]
    charge = p.p.COST[status] / 100 + (choice[..., 0, None] != 0) * 0.06
    pair = integrate(charge, mass)
    rates = np.stack(
        [integrate((status == k).astype(float), mass).mean(-1) for k in range(4)],
        axis=-1,
    )
    calls = integrate(obs["calls"], mass).mean(-1)
    probeRate = np.stack(
        [(choice[..., 0] == k).mean(axis=(2, 3, 4)) for k in range(4)], axis=-1
    )
    # Diagnostic semantic classification, before applying the audit history.
    logits = v["margins"][:, :, 0, index] * v["scale"][:, :, None]
    signed = logits * np.tile([1, -1], 24)
    right = (signed > 0) + 0.5 * (signed == 0)
    oracle = p.inspect(mass)["planned"].mean(axis=(1, 2, 3))
    cost = pair.mean(-1)
    if np.any(cost < oracle - 1e-12):
        raise ArithmeticError("Dominated full-information one-bit lower bound")
    return {
        **obs,
        **compare(pair, rates),
        "pair": pair,
        "cost": cost,
        "mass": mass,
        "rates": rates,
        "expectedCalls": calls,
        "probeRate": probeRate,
        "oracle": oracle,
        "semantic": right,
        "choice": choice,
    }


def report():
    v = d.io.load(d.DEST, d.PINS[5966])
    for k, x in d.report()[1].items():
        np.testing.assert_array_equal(v[k], x)
    results = compute(v)
    return {
        "run": 5967,
        "registration": d.feed.REG,
        "source": d.PINS[5966],
        "models": d.feed.MODELS,
        "families": p.p.FAMILIES,
        "worlds": WORLDS,
        "arms": p.ARMS,
        "controls": CONTROLS,
        "status": p.p.STATUS,
        "candidate": bool(results["keep"].all()),
        "axes": "choice=model,arm,history,notice,family,triple. status replaces triple by state. Pair=model,arm,world,pair. Rates last axis is outcome status. Deltas positive if joint is better. Semantic gives half credit to ties.",
    }, results


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
