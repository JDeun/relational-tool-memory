"""Read blinded identifier memories without using current tool operation labels."""

import numpy as np
import rtm_context_predict as ridge
import rtm_identifier_policy as policy

cal = ridge.policy
FEATURES = (
    "rtm",
    "permuted",
    "joint",
    "noEpisode",
    "product",
    "outer",
    "noWrite",
    "cosine",
    "direct",
    "table",
    "neutral",
)
MIX = (
    "rtm",
    "permuted",
    "joint",
    "noEpisode",
    "product",
    "outer",
    "noWrite",
    "cosine",
    "direct",
    "table",
    "neutral",
)
ARMS = FEATURES + ("blind", "directMean") + tuple("mix_" + name for name in MIX)
DIRECT = (
    "product",
    "outer",
    "noWrite",
    "cosine",
    "direct",
    "table",
    "neutral",
    "blind",
    "directMean",
    "mix_product",
    "mix_outer",
    "mix_noWrite",
    "mix_cosine",
    "mix_direct",
    "mix_table",
    "mix_neutral",
)
Y = ridge.Y
MIX_GRID = np.array([0.0, 0.125, 0.25, 0.5, 1.0])
DEV = 64


def aligned(v, order, flip):
    if (
        len(v) != 112
        or not np.array_equal(np.sort(order), np.arange(112))
        or (flip.shape != (112,) or not np.isin(flip, [0, 1]).all())
    ):
        raise ValueError("Invalid independent question or memory order")
    x = v[np.argsort(order)]
    return np.where(flip.reshape(112, *([1] * (x.ndim - 1))) != 0, -x, x)


def fit(x, y):
    return cal.cross_predict(np.stack([x, -x], axis=1), y)


def evidence(text, values, orders, display, y=Y):
    one, flip, two = orders

    def align(x):
        return aligned(x, one, flip)

    pos, neg = values["h"].astype(float), values["badH"].astype(float)
    np.testing.assert_array_equal(pos[[0, 2, 4, 6]], neg[[0, 2, 4, 6]])
    np.testing.assert_allclose(
        values["logits"][0], values["queryLogits"], rtol=0, atol=0.001
    )
    e, r = ridge.binding.writes(
        values["mlpInput"], values["record_mlpInput"], text["ids"], text["devNotes"]
    )
    np.testing.assert_allclose(e, values["e"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(r, values["r"], rtol=0, atol=1e-10)
    joint = pos[1] - neg[1]
    alone = pos[3] - neg[3]
    d = (joint - alone, (pos[5] - neg[5]) - (pos[7] - neg[7]), joint, alone, e * r)
    base = [fit(align(z), y) for z in d]
    # A linear kernel on the full normalized e outer r features.
    ep = cal.unit(e[np.argsort(one)])
    rel = cal.unit(align(r))
    gram = (ep @ ep.T) * (rel @ rel.T)
    gram = np.kron(gram, np.array([[1.0, -1.0], [-1.0, 1.0]]))
    base.append(ridge.outer_score(gram, y))
    # Identical queries in the two worlds, with the same paired training labels.
    z = pos[0, np.argsort(one)]
    base.append(cal.cross_predict(np.stack([z, z], axis=1), y))
    cos = align(ridge.similarity(values["record_mlpInput"], text["ids"]))
    base.append(np.stack([cos, -cos], axis=1))
    for name, perm in (("direct", display), ("table", two)):
        scores = values[name + "_logits"]
        base.append(ridge.grouped(scores[:, 0] - scores[:, 1], perm))
    base.append(np.zeros_like(base[-1]))
    blind = values["queryLogits"][np.argsort(one)].astype(float)
    return np.stack(base), blind[:, 0] - blind[:, 1]


def mixture(p, aux, y):
    z = p[None] + MIX_GRID[:, None] * (aux - p)[None]
    losses = ((z[:, :DEV] - y) ** 2).mean(1)
    index = int(losses.argmin())
    return z[index], MIX_GRID[index], losses


def calibrate(scores, blind, y=Y):
    if (
        scores.shape != (len(FEATURES), 112, 2)
        or blind.shape != (112,)
        or not np.isfinite(scores).all()
        or not np.isfinite(blind).all()
    ):
        raise ValueError("Invalid development/transfer data")
    scales, cv = map(
        np.stack, zip(*(cal.calibrate(s[:DEV], y) for s in scores), strict=True)
    )
    base = cal.sigmoid(scales[:, None] * cal.balanced(scores))
    np.testing.assert_array_equal(base[FEATURES.index("noWrite")], 0.5)
    avg = (base[FEATURES.index("direct")] + base[FEATURES.index("table")]) / 2
    blends, weights, losses = map(
        np.stack,
        zip(
            *(mixture(avg, base[FEATURES.index(name)], y) for name in MIX), strict=True
        ),
    )
    blind_p = cal.sigmoid(blind)
    prob = np.concatenate((base, blind_p[None], avg[None], blends))
    swapped = 1 - prob
    swapped[ARMS.index("blind")] = blind_p
    worlds = np.stack((prob, swapped), axis=1)
    return {
        "scale": scales,
        "cv": cv,
        "weight": weights,
        "blendCV": losses,
        "dev": worlds[:, :, :DEV],
        "prob": worlds[:, :, DEV:],
    }


def schedules(prob, q=0.25, price=0.04, cap=12):
    if prob.shape != (len(ARMS), 2, 48):
        raise ValueError("Expected probability per method, direction and question")
    decision = policy.plan(prob, q=q, price=price, cap=cap)
    excluded = [ARMS.index(k) for k in ("blind", "noWrite", "neutral")]
    decision["pre"][excluded] = prob[excluded]
    decision["mask"][excluded] = False
    decision["gain"][excluded] = 0
    ties = np.random.default_rng(policy.TIE_SEED).permutation(48)
    decision["order"][excluded] = np.argsort(ties)
    np.testing.assert_array_equal(decision["mask"][:, 0], decision["mask"][:, 1])
    np.testing.assert_array_equal(decision["order"][:, 0], decision["order"][:, 1])
    for key in ("pre", "mask", "order"):
        for j in excluded:
            np.testing.assert_array_equal(decision[key][j, 0], decision[key][j, 1])
    # Diagnostic: same number of probes, least confident predictions first.
    gains = np.round(decision["gain"], 14)
    order = np.lexsort((np.broadcast_to(ties, gains.shape), gains), axis=-1)
    decision["uncertain"] = np.argsort(order, axis=-1) < decision["mask"].sum(
        -1, keepdims=True
    )
    return decision
