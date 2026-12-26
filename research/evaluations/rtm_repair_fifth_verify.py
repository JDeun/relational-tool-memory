"""R6320. Independent small enumeration, grouped sampling and probability audits."""

import numpy as np
import rtm_repair_fifth_detail as detail
import rtm_repair_fifth_reference as ref
import rtm_repair_stream_check as history

score = detail.score
policy = detail.policy
io = policy.io
PINS = policy.PINS
DEST = policy.file(6320, "verify")
COUNT = 200000


def verify_ties():
    rng = np.random.default_rng(632001)
    errors = []
    for _ in range(16):
        priority = rng.integers(3, size=5)
        mass = rng.dirichlet(np.ones(5))
        loss = rng.random(5)
        chance = score.inclusion(priority, mass)
        exact = ref.tiny(priority, mass, loss)
        errors.append(abs(exact - (1 - (mass * (1 - chance)) @ loss)))
    if max(errors) > 1e-12:
        raise ValueError("Tie treatment")
    return np.asarray(errors)


def sample(x, z, i, j, e):
    # Keep the true winner axis separate, then draw an observed change.
    # The analyst's conditional loss is never used by the priority policy.
    choice = x["choice"][i, j, 0]
    high = choice[..., None] == z["high"][:, :, None, :]
    changed = np.where(high, 0.5, 0.125)
    prob = (
        z["law"][e][None, None, :, :, None]
        * np.stack([1 - changed, changed], -1)
        / (48 * 4)
    )
    loss = np.broadcast_to(np.where(high, 0.125, 0.5)[..., None], prob.shape)
    confidence = x["confidence"][i, j, 0]
    p_first = (1 - confidence) * 0.125 + confidence * 0.5
    risk0 = ((1 - confidence) * 0.875 * 0.5 + confidence * 0.5 * 0.125) / (1 - p_first)
    risk1 = ((1 - confidence) * 0.125 * 0.5 + confidence * 0.5 * 0.125) / p_first
    priority = np.broadcast_to(np.stack([risk0, risk1], -1)[..., None, :], prob.shape)
    return ref.draw(
        priority.ravel(), prob.ravel(), loss.ravel(), COUNT, 632002 + 6 * i + 3 * j + e
    )


def report():
    results = []
    for n, m in ((6316, policy), (6317, score.world), (6318, score), (6319, detail)):
        x = io.load(m.DEST, PINS[n])
        replay = m.report()[1]
        if replay.keys() != x.keys():
            raise ValueError("Missing result")
        for key, value in x.items():
            np.testing.assert_allclose(replay[key], value, rtol=0, atol=1e-11)
        results.append(x)
    x, z, r, d = results
    b = io.load(policy.old.scope.previous.train.DEST, PINS[6274])
    law = history.mass(b["test"])
    np.testing.assert_allclose(z["law"], law, rtol=0, atol=1e-12)
    prior = io.load(score.world.old.DEST, PINS[6311])["success"].mean((3, 4))
    np.testing.assert_allclose(
        r["rates"][:, :, :, 0], 0.25 + 0.75 * prior, rtol=0, atol=1e-11
    )
    draws = np.asarray(
        [sample(x, z, i, j, e) for i, j, e in np.ndindex(2, 2, 3)]
    ).reshape(2, 2, 3, 2)
    target = r["rates"][:, :, 0, 4]
    t = (draws[..., 0] - target) / draws[..., 1]
    if not np.isfinite(t).all() or np.max(abs(t)) > 5:
        raise ArithmeticError("Draws inconsistent", t)
    for i, j in np.ndindex(2, 2):
        v = r["rates"][i, j]
        m = v.mean(-1)
        candidate = m[0, 4]
        checks = [
            candidate >= m[0, 0] + 0.005 - 1e-12,
            candidate >= m[0, 1] + 0.001 - 1e-12,
            candidate >= m[0, 2] + 0.001 - 1e-12,
            np.all(v[0, 4] >= v[0, 0] - 0.002 - 1e-12),
            candidate >= max(m[5:].max(), m[0, 5:].max()) + 0.01 - 1e-12,
            candidate >= m[4].max() + 0.03 - 1e-12,
        ]
        np.testing.assert_array_equal(checks, d["checks"][i, j])
    return {
        "run": 6320,
        "registration": policy.REG,
        "sources": [PINS[k] for k in (6274, 6311, 6316, 6317, 6318, 6319)],
        "samplesPerCell": COUNT,
        "layout": "Mean and sampling standard error by model, seed and environment. Monte Carlo numerical checks reuse the same cases, not independent statements.",
    }, {"draws": draws, "target": target, "z": t, "tieErrors": verify_ties()}


if __name__ == "__main__":
    io.save(DEST, *report())
