"""Audit the eleven paired controls from the observed record bytes alone."""

import numpy as np

_BITS = np.array([15, 240, 51, 204, 85, 170, 102, 153], np.uint8)
_RULE = np.unpackbits(_BITS[:, None], axis=1, bitorder="little").astype(bool)
_POPCOUNT = np.array([x.bit_count() for x in range(256)])
_TOL = 1e-12


def _validate(sim, observed, choice, past_choice, states, actions):
    if (
        sim.ndim != 2
        or not len(sim)
        or sim.shape[1] != 80
        or sim.dtype != np.float64
        or not np.isfinite(sim).all()
        or (np.abs(sim) > 1 + _TOL).any()
    ):
        raise ValueError("Expected 80 finite cosine similarities per request")
    n = len(sim)
    if (
        observed.shape != (n, 80, 8)
        or observed.dtype.kind not in "iu"
        or not np.isin(observed, (0, 1)).all()
    ):
        raise ValueError("Invalid binary records")
    for index in (choice, past_choice):
        if (
            index.shape != (n,)
            or index.dtype.kind not in "iu"
            or not np.isin(index, np.arange(8)).all()
        ):
            raise ValueError("Invalid question")
    if (
        states.shape != (n, 8)
        or states.dtype.kind not in "iu"
        or not (np.sort(states) == np.arange(8)).all()
    ):
        raise ValueError("Invalid displayed state order")
    if actions.shape != (n, 2, 8, 2, 11) or actions.dtype.kind != "b":
        raise ValueError("Invalid direct action tensor")


def _summed(bits, mass, allowed):
    """Audit a rule decision and its statewise vote with the same posterior."""
    weight = mass * allowed
    total = weight.sum(axis=1, keepdims=True)
    posterior = weight / np.where(total > 0, total, 1)
    winner = np.where(allowed, posterior, -1).argmax(axis=1)
    match = np.packbits(bits[:, 0], axis=1, bitorder="little") == _BITS
    # Accept only a whole competing rule, never a mixture of tied rules.
    regret = posterior.max(axis=1) - (posterior * match).sum(axis=1)
    wrong = bits[:, 0] != _RULE[winner]
    if (
        not (match & allowed).any(axis=1).all()
        or (regret > _TOL).any()
        or (wrong & (total == 0)).any()
    ):
        raise AssertionError("Incompatible or inferior maximum-mass rule")
    margin = posterior @ (2 * _RULE.astype(int) - 1)
    changed = (margin > 0) != bits[:, 1]
    if (changed & ((np.abs(margin) > _TOL) | (total == 0))).any():
        raise AssertionError("Incorrect statewise vote")
    return int(wrong.sum() + changed.sum())


def check(sim, observed, choice, past_choice, states, actions):
    """Return the number of different row bits accepted only at numerical ties."""
    args = tuple(map(np.asarray, (sim, observed, choice, past_choice, states, actions)))
    _validate(*args)
    sim, observed, choice, past_choice, states, actions = args
    records = np.packbits(observed, axis=2, bitorder="little")
    distance = _POPCOUNT[records ^ _BITS]
    likelihood = 3 ** (8 - distance)
    row = np.arange(len(sim))
    closest = sim.argmax(1)
    order = states.argsort(axis=1)
    tolerated = 0
    for reply, past in np.ndindex(2, 2):
        # Historical replies constrain the latent profile of just one record.
        # A present reply constrains the final prediction after pooling.
        odds = likelihood.copy()
        allowed = _RULE[:, choice].T == reply
        if past:
            odds[row, closest] *= _RULE[:, past_choice].T == reply
            allowed.fill(True)
        tied = odds == odds.max(axis=2, keepdims=True)
        count = tied.sum(axis=2)
        bits = actions[row[:, None], reply, order, past].swapaxes(1, 2)
        discounted = sim - np.log(count) / 16
        for j, score in enumerate((discounted, sim, discounted)):
            peaks = np.where(tied, score[..., None], -2.0)
            if j == 2:
                peaks[row, closest] = -2.0
            winner = np.where(allowed, peaks.max(axis=1), -np.inf).argmax(axis=1)
            np.testing.assert_array_equal(
                bits[:, j], _RULE[winner], err_msg=f"peak {j}"
            )

        # Absolute exponentials are safe here because |beta * cosine| <= 64.
        # Sum per-record contributions without using the production matrix product.
        votes = tied / count[..., None]
        for j, beta in enumerate((4, 16, 64, 16)):
            if j == 3:
                votes = odds / odds.sum(axis=2, keepdims=True)
            mass = (np.exp(beta * sim)[..., None] * votes).sum(axis=1)
            columns = [3 + j, 6 + j] if j < 3 else [9, 10]
            tolerated += _summed(bits[:, columns], mass, allowed)
    return tolerated
