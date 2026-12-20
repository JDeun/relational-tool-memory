"""R5982. Run the selected repairs on all four lexical permutations per situation."""

import numpy as np
import rtm_clause_decision as d
import rtm_dispatch_outcome as old

DEST = d.file(5982, "binding-score")
policy = d.policy
CONTROLS = old.CONTROLS


def weights(q):
    z = np.stack([q, 1 - q, np.full_like(q, 0.5)])
    return policy.states(
        np.where(np.tile(d.SIGN, 24) > 0, z[..., None], 1 - z[..., None])
    )


def execute(choice):
    if choice.shape != (2, 9, 4, 96, 4, 3):
        raise ValueError("Wrong choice table")
    # Reuse both halves of the exact R5967 operator with one record per
    # situation, ensuring that all four notices face the identical payload.
    ids = np.arange(96).reshape(24, 4)
    first = old.execute(np.take(choice, ids[:, :2].ravel(), axis=3))
    second = old.execute(np.take(choice, ids[:, 2:].ravel(), axis=3))
    order = np.argsort(np.r_[ids[:, :2].ravel(), ids[:, 2:].ravel()])
    return {
        k: np.take(np.concatenate([first[k], second[k]], axis=3), order, axis=3)
        for k in first
    }


def means(x, mass):
    by_notice = np.einsum("mahifs,whis->mawi", x, mass) / 16
    return by_notice.reshape(2, 9, 3, 24, 4).mean(-1)


def correctness(z):
    return (z > 0) + 0.5 * (z == 0)


def diagnostics(v, idx):
    y = np.tile(d.SIGN, 24)
    fields = np.tile(np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]), (24, 1))
    axes = np.take(v["axes"], idx, axis=2)
    role = correctness(axes * fields)
    logits = np.take(v["margins"], idx, axis=-1)
    semantic = correctness(logits[:, :, 0] * v["scale"][:, :, None] * y)
    mask = semantic.reshape(2, 7, 24, 4)
    all_four = (mask == 1).all(-1)
    # Average oriented interaction across the four permutations, for each context.
    signs = np.array([[1.0], [-1.0]]) * y
    interaction = np.take(v["interaction"], idx, axis=-1)
    simple = np.take(v["unbound"], idx, axis=-1)
    terms = np.stack([logits[:, 0], simple, interaction], axis=1)
    effect = (terms * signs).reshape(2, 3, 2, 24, 4).mean((2, 4))
    np.testing.assert_allclose(
        effect[:, 0], effect[:, 1] + effect[:, 2], atol=1e-12, rtol=0
    )
    return {"role": role, "semantic": semantic, "allFour": all_four, "effect": effect}


def compute(v, diagnostic=diagnostics):
    idx = np.argsort(d.feed.shuffle())[96:]
    choice = np.take(v["decisions"], idx, axis=3)
    obs = execute(choice)
    mass = weights(v["q"])
    status = obs["status"]
    charge = policy.p.COST[status] / 100 + (choice[..., 0, None] != 0) * 0.06
    pair = means(charge, mass)
    rates = np.stack(
        [means((status == j).astype(float), mass).mean(-1) for j in range(4)], -1
    )
    stats = old.compare(pair, rates)
    diag = diagnostic(v, idx)
    stats["prediction"] = (diag["semantic"][:, 0].mean(-1) >= 0.75) & (
        stats["delta"][:, 3, 0] >= 0.02
    )
    oracle = policy.inspect(mass)["planned"].mean((1, 2, 3))
    if (pair.mean(-1) < oracle - 1e-12).any():
        raise ValueError("Dominated perfect notice information")
    probes = np.stack([(choice[..., 0] == j).mean((2, 3, 4)) for j in range(4)], -1)
    return {
        **obs,
        **stats,
        **diag,
        "mass": mass,
        "pair": pair,
        "cost": pair.mean(-1),
        "choice": choice,
        "rates": rates,
        "oracle": oracle,
        "probeRate": probes,
        "expectedCalls": means(obs["calls"], mass).mean(-1),
    }


def report():
    v = d.io.load(d.DEST, d.PINS[5981])
    for k, x in d.report()[1].items():
        np.testing.assert_array_equal(x, v[k])
    out = compute(v)
    return {
        "run": 5982,
        "registration": d.feed.REG,
        "source": d.PINS[5981],
        "arms": d.ARMS,
        "models": d.feed.MODELS,
        "worlds": old.WORLDS,
        "families": policy.p.FAMILIES,
        "status": policy.p.STATUS,
        "controls": CONTROLS,
        "candidate": bool(out["keep"].all()),
        "axes": "R5967 axes with four notices per situation. Effect=model,(full,separate sum,interaction),situation. Role=model,memory,notice,(actor,event). Ties count for half.",
    }, out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
