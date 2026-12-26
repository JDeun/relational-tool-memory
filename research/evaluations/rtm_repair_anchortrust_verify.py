"""R6975. Enumerate latent labeling errors, stopping times and ticket decisions."""

from itertools import product

import numpy as np
import rtm_repair_anchortrust_policy as src
import rtm_repair_anchorway_verify as archive

io, PINS = src.io, src.PINS
DEST = src.file(6975, "verify")
OBS = np.array(list(product((-1, 0, 1), repeat=4)))
DEN = 7**4 * 10**4 * 4


def histories():
    """Integer weights. Draw corruption even for controls that stay silent."""
    weights = np.zeros((7, 2, 81), dtype=np.int64)
    index = {tuple(row): j for j, row in enumerate(OBS)}
    for path, sign in enumerate((1, -1)):
        for active in product((0, 1), repeat=4):
            n = sum(active)
            w = 4**n * 3 ** (4 - n)
            base = np.asarray(active) * sign
            good, bad = index[tuple(base)], index[tuple(-base)]
            weights[1, path, good] += w * 40000
            weights[6, path, bad] += w * 40000
            for env, error in ((3, 4000), (4, 14000)):
                weights[env, path, good] += w * (40000 - error)
                weights[env, path, bad] += w * error
            for local in product((1, -1), repeat=4):
                observed = base * local
                count = 4 * w * 9 ** local.count(1)
                weights[2, path, index[tuple(observed)]] += count
                observed[:2] *= -1
                weights[5, path, index[tuple(observed)]] += count
    weights[0] = (3 * weights[2] + weights[3]) // 4
    if not (weights.sum(-1) == DEN).all():
        raise ValueError("Lost control probability")
    return weights


def decisions(nominal):
    """Sum full histories sharing the observed prefix or recent suffix."""
    h = np.zeros((7, 81))
    stop = np.full(h.shape, 4, dtype=int)
    stop[1] = 0
    for j, obs in enumerate(OBS):
        for length in range(1, 5):
            match = (OBS[:, :length] == obs[:length]).all(1)
            plus, minus = nominal[:, match].sum(-1)
            if 20 * max(plus, minus) >= 19 * (plus + minus) or length == 4:
                h[0, j] = (plus - minus) / (plus + minus)
                h[3, j] = np.sign(plus - minus)
                stop[0, j] = stop[3, j] = length
                break
        for step, value in enumerate(obs, 1):
            if value:
                h[2, j], stop[2, j] = value, step
                break
        h[4, j] = np.sign(obs.sum())
        plus, minus = nominal[:, j]
        h[5, j] = (plus - minus) / (plus + minus)
        plus, minus = nominal[:, (OBS[:, 2:] == obs[2:]).all(1)].sum(-1)
        h[6, j] = (plus - minus) / (plus + minus)
    return h, stop


def actions(anchor, grid):
    """Restore the original display layout and evaluate the affine role contrast."""
    bits, roles = anchor["sign"], anchor["route"]
    if (
        bits.shape != (2, 13, 3, 1024, 2)
        or roles.shape != bits.shape[:-1]
        or not np.isin(bits, [-1, 0, 1]).all()
        or not np.isfinite(roles).all()
    ):
        raise ValueError("Invalid R6970 decoded signs or roles")
    order, strong, pos, ticket, z = np.indices((2, 2, 2, 64, 2))
    displayed = np.where(order == strong, pos, 1 - pos)
    row = np.ravel_multi_index((ticket, order, displayed, pos, z), (64, 2, 2, 2, 2))
    d = 2 * displayed - 1
    result = []
    for mean in grid:
        k = 1 + int(np.sign(mean))
        u, v = np.moveaxis(bits[:, :, k][..., row, :].astype(float), -1, 0)
        role = roles[:, :, k][..., row].astype(float).clip(-1, 1)
        # For a fixed sign convention, P(E) is affine in path belief.
        h = np.full((1, 13, 1, 1, 1, 1, 1), float(mean))
        h[:, 5], h[:, 6] = 1, 0
        p = 0.5 + h * np.where(u * v < 0, 0.5, np.where(u * v > 0, -0.2, 0.0))
        score = (30 * u + p * (49 * d * role - 31 * u)) / 60
        score[:, 7] = 2 * pos - 1
        result.append(np.where(abs(score) <= 1e-12, 0, np.sign(score)).astype(np.int8))
    result = np.stack(result, axis=2)
    if not np.array_equal(result[:, :, np.isin(grid, [-1, 0, 1])], anchor["choice"]):
        raise ValueError("R6970 reference decisions changed")
    return result


def expected(choice, side, latent, weights, h, stop):
    """Integrate actual target states and then marginalize the observation tree."""
    correct = np.zeros((2, 13, choice.shape[2], 2, 64))
    for order, strong, pos in np.ndindex(2, 2, 2):
        selected = choice[:, :, :, order, strong, pos]
        weak = (side != strong).astype(int)
        for target, state in enumerate(archive.replay.STATES):
            hit = np.where(selected == 0, 0.5, selected == state[weak, None])
            correct += np.einsum("mbgtz,pz->mbgpt", hit, latent[:, pos, :, target]) / 8
    joint = weights / (2 * DEN)
    groups = np.unique(h)
    group_mass = np.einsum("epj,rgj->erpg", joint, h[:, None, :] == groups[:, None])
    rates = np.einsum("erpg,mbgpt->ermbt", group_mass, correct)
    sq = ((h[:, None, :] - np.array([[1], [-1]])) / 2) ** 2
    brier = np.einsum("epj,rpj->er", joint, sq)
    calls = joint.sum(1) @ (2 * stop.T)
    return rates, brier, calls


def verify(data, count, anchor, policy, score):
    weights = histories()
    h, stop = decisions(weights[0])
    grid = np.unique(h)
    choice = actions(anchor, grid)
    # R6973 kept distinct binary encodings of mathematically identical
    # posteriors. Every encoding must point to the very same decision.
    frozen = policy["grid"]
    if not np.array_equal(frozen, np.unique(policy["h"])):
        raise ValueError("Grid does not reproduce the saved beliefs")
    match = abs(frozen[:, None] - grid) <= 1e-12
    if not (match.sum(1) == 1).all() or not match.any(0).all():
        raise ValueError("Missing or ambiguous grid value")
    columns = match.argmax(1)
    votes = choice[:, :, columns]
    for key, actual in (("obs", OBS), ("stop", stop), ("choice", votes)):
        if not np.array_equal(policy[key], actual):
            raise ValueError(f"Incorrect {key} table")
    side = archive.requested(data)
    latent = archive.latent(count, archive.path_signs(data), archive.activation(count))
    rates, brier, calls = expected(choice, side, latent, weights, h, stop)

    def error(source, key, actual):
        saved = source[key]
        if saved.shape != actual.shape or not np.isfinite(saved).all():
            raise ValueError(f"Incomplete {key} panel")
        return abs(saved - actual)

    errors = {
        "massError": error(score, "mass", weights / DEN).max(-1),
        "hError": error(policy, "h", h).max(-1),
        "gridError": error(policy, "grid", grid[columns]),
        "rateError": error(score, "rate", rates).max(-1),
        "brierError": error(score, "brier", brier),
        "callsError": error(score, "calls", calls),
    }
    worst = max(x.max() for x in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Inconsistent history, forecast, cost or expected accuracy")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "checked": np.asarray(rates.size),
        "decisions": np.asarray(votes.size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(archive.src.DEST, PINS[6967])
    count = io.load(archive.law.DEST, PINS[6926])["count"]
    anchor = io.load(archive.src.file(6970, "policy"), PINS[6970])
    policy = io.load(src.file(6973, "policy"), PINS[6973])
    score = io.load(src.file(6974, "score"), PINS[6974])
    return {
        "run": 6975,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6967, 6970, 6973, 6974)],
        "layout": "Integer latent masks and exact prefix stopping, affine votes and R6972 target enumeration. Checked counts individual ticket rates. Decisions counts votes at all distinct beliefs.",
    }, verify(data, count, anchor, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
