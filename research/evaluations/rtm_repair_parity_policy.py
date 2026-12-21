"""R6858. Lock three predictions for the same purchased observation on new histories."""

import numpy as np
import rtm_repair_dualcheck_data as experiment
import rtm_repair_dualcheck_policy as base
import rtm_repair_parity_bound as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6858, "policy")
METHODS = ("adjusted", "stable", "marginal")


def histories(panel):
    rng = np.random.default_rng(src.SEEDS[panel])
    shape = (24, 64)
    kind = rng.integers(2, size=shape)
    swap = rng.integers(2, size=shape)
    mask = rng.integers(4, size=shape)
    rng.integers(1, 3, size=shape)
    draws = rng.random((*shape, 25))[..., :24]
    raw = (
        draws[..., None] >= experiment.LAW[panel, kind].cumsum(-1)[..., None, :3]
    ).sum(-1)
    code = np.where(swap[..., None], np.take([0, 2, 1, 3], raw), raw) ^ mask[..., None]
    start = rng.integers(4, size=(*shape, 25), dtype=np.uint8)
    return code.astype(np.uint8), start[..., -1]


def tables(law, probe):
    if (
        law.shape != (*probe.shape, 4)
        or not np.isin(probe, [0, 1]).all()
        or not np.isfinite(law).all()
        or law.min() < 0
    ):
        raise ValueError("Invalid forecast inputs")
    np.testing.assert_allclose(law.sum(-1), 1, rtol=0, atol=1e-12)
    joint = law.reshape(*probe.shape, 2, 2)
    oriented = np.where(probe[..., None, None] == 0, joint, joint.swapaxes(-1, -2))
    # Uniformly locate the first reversal. The response is unknown at lock time.
    inverted = (oriented[..., ::-1, :] + oriented[..., ::-1]) / 2

    def more(table):
        return (table[..., 1] - table[..., 0] > 1e-12).astype(np.uint8)

    stable = more(oriented)
    marginal = np.broadcast_to(more(oriented.sum(-2))[..., None], stable.shape)
    adjusted = np.stack(
        [more(((100 - r) * oriented + r * inverted) / 100) for r in src.RHO]
    )
    np.testing.assert_array_equal(adjusted[3], marginal)
    np.testing.assert_array_equal(adjusted[0], stable)
    return np.stack(
        [
            adjusted,
            np.broadcast_to(stable, adjusted.shape),
            np.broadcast_to(marginal, adjusted.shape),
        ],
        axis=1,
    )


def plan(history, prob, ticket):
    if history.shape != (2, 24, 64, 24):
        raise ValueError("Expected two fresh panels")
    dist, _ = base.learn(history)
    # Selection is frozen independently of rho. Use the audited adaptive rule.
    expanded = np.broadcast_to(dist[:, None], (2, 4, *dist.shape[1:]))
    selected = base.choose(expanded, prob, ticket)["select"][:, 0, :, 0, 0]
    matched = np.take(dist[..., 0, :], ticket, axis=1)
    aligned = np.broadcast_to(matched[:, None], (*selected.shape, 4))
    return {
        "dist": dist[..., 0, :],
        "select": selected,
        "answers": tables(aligned, selected),
    }


def report():
    prior = io.load(experiment.prior.file(6847, "policy"), PINS[6847])["probability"]
    old = io.load(experiment.DEST, PINS[6851])
    h, start = (
        np.stack(w) for w in zip(*(histories(p) for p in range(2)), strict=True)
    )
    if np.any((h == old["history"][:, 0]).all(-1)):
        raise ValueError("Reused history")
    return {
        "run": 6858,
        "registration": REG,
        "sources": [PINS[n] for n in (6847, 6851, 6853, 6857)],
        "models": experiment.MODELS,
        "methods": METHODS,
        "seeds": src.SEEDS,
        "layout": "Public historical transitions and starting settings by panel, pair and path. Probe by panel, model, request and path. Answers prepend risk level and method, append both possible probe XOR values. Same probe for all methods and risk levels.",
    }, {"history": h, "start": start, **plan(h, prior, old["ticketPair"])}


if __name__ == "__main__":
    io.save(DEST, *report())
