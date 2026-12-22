"""Scoring only. Open scheduled checks without exposing the other branch."""

import numpy as np
import rtm_repair_memopair_data as p
from rtm_repair_memodispute_score import submit


def ask(original, rows, bits, choice, caller=submit):
    """Selection is frozen. Route only the single requested receipt to the validator."""
    if choice.shape != rows.shape or bits.shape != (*rows.shape, 8, 5):
        raise ValueError("Request shape")
    a, b, c, d, q = np.moveaxis(bits, -1, 0)
    mask = (4 * q + 2 * (a ^ b) + (c ^ d)) == choice[..., None]
    if not (mask.sum(-1) == 1).all():
        raise ValueError("Unknown diagnostic")
    # Reuse duplicate validator calls within the scoring suite, never their
    # responses across policy branches or distinct requests.
    receipts = bits[mask].reshape(*rows.shape, 5)
    found = {}
    result = np.empty_like(choice, dtype=int)
    for i in np.ndindex(choice.shape):
        j = int(rows[i])
        receipt = receipts[i]
        key = j, tuple(receipt)
        if key not in found:
            found[key] = caller(
                int(original["kind"][j]),
                receipt.copy(),
                original["transport"][j],
                original["lane"][j],
            )
        result[i] = found[key]
    if not np.isin(result, (0, 1)).all():
        raise ValueError("Invalid reply")
    return result, ~mask


def present(source, d, choice):
    rows, _ = p.pairs(source)
    return ask(
        source,
        np.broadcast_to(rows, choice.shape),
        np.broadcast_to(d["bits"][128:], (*choice.shape, 8, 5)),
        choice,
    )


def historical(source, index, choice):
    # The bank is from R8254, held out of fitting, hence south not north.
    prior = p.io.load(p.last.DEST, p.PINS[8254])
    _, bank, _ = p.simulation(p.pairs(source)[1])
    ix = bank[np.broadcast_to(index, choice.shape)]
    rows = 128 + np.random.default_rng(p.last.SEED).permutation(128)[ix]
    return ask(source, rows, prior["bits"][128:][ix], choice)[0]


def draws(group, seed):
    if group.shape != (128,) or not np.array_equal(
        np.sort(group), np.repeat(np.arange(16), 8)
    ):
        raise ValueError("Invalid pairing")
    picks = np.random.default_rng(seed).integers(8, size=(4096, 8))
    return (picks[..., None] == np.arange(8)).sum(1)[:, group % 8]


def interval(samples):
    return np.quantile(samples, (0.025, 0.975), axis=1).transpose(1, 2, 0)
