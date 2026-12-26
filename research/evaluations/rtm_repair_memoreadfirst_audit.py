"""Audit the conditional history read and restoration without role labels."""

import numpy as np


def _field(data, name, shape, kinds):
    a = np.asarray(data[name])
    if a.shape != shape or a.dtype.kind not in kinds or not np.isfinite(a).all():
        raise ValueError(f"Invalid {name} field")
    return a


def _posterior(old, ids, choice):
    # Reconstruct both branches only for distinct records actually admitted.
    similarities = np.asarray(old["sim"][ids])
    history = np.asarray(old["observed"][ids])
    if (
        similarities.shape != (len(ids), 80)
        or similarities.dtype.kind != "f"
        or not np.isfinite(similarities).all()
        or (np.abs(similarities) > 1 + 1e-12).any()
        or history.shape != (len(ids), 80, 8)
        or history.dtype.kind not in "iu"
        or not np.isin(history, (0, 1)).all()
    ):
        raise ValueError("Invalid admitted record")
    states = np.arange(8)
    axes = [(states & mask) != 0 for mask in (4, 2, 1)]
    axes.append(axes[1] == axes[2])
    rules = np.array([rule for axis in axes for rule in (~axis, axis)])
    # Signed agreement is 8 minus twice the Hamming distance.
    correlation = (2.0 * history - 1) @ (2.0 * rules.T - 1)
    tie = correlation == correlation.max(axis=2, keepdims=True)
    per_rule = np.exp(16.0 * similarities.astype(float)) / tie.sum(axis=2)
    support = np.einsum("ij,ijk->ik", per_rule, tie)
    matches = rules[:, choice[ids]].T
    mass = np.stack((support * ~matches, support * matches), axis=1)
    total = mass.sum(axis=2, keepdims=True)
    if (total <= 0).any():
        raise ValueError("Unsupported diagnostic response")
    return mass / total


def audit(x, old, fitted, v):
    """Check one frozen backbone's two branches, A-B-A replay and readouts."""
    eq = np.testing.assert_array_equal
    ix = _field(v, "testIndex", (512,), "iu")
    mate = _field(v, "mate", (512,), "iu")
    eq(np.sort(ix), np.repeat(np.arange(128), 4))
    eq(np.sort(mate), np.arange(512))
    eq(ix[mate], ix)
    eq(mate[mate], np.arange(512))
    if (mate == np.arange(512)).any():
        raise ValueError("Each request needs a distinct paired directive")
    states = _field(old, "states", (128, 8), "iu")
    choice = _field(old, "partialchoice", (128,), "iu")
    eq(np.sort(states, axis=1), np.broadcast_to(np.arange(8), states.shape))
    if not np.isin(choice, np.arange(8)).all():
        raise ValueError("Invalid diagnostic state")
    unobserved = np.nonzero(states != choice[:, None])[1].reshape(128, 7)
    eq(_field(x, "row", (512,), "iu"), unobserved[ix, 1])

    tokens = np.asarray(x["tokens"])
    if tokens.ndim != 2:
        raise ValueError("Missing sequence dimension")
    _field(x, "tokens", (512, tokens.shape[1]), "iu")
    bounds = _field(x, "bounds", (512, 3), "iu")
    if (
        (tokens < 0).any()
        or (bounds[:, 0] < 0).any()
        or (bounds[:, :-1] >= bounds[:, 1:]).any()
        or (bounds[:, 2] >= tokens.shape[1]).any()
    ):
        raise ValueError("Invalid token IDs or clause boundaries")
    scores = _field(x, "scores", (512, 2), "f")
    cosine = _field(x, "cosine", (512,), "f")
    threshold = _field(fitted, "threshold", (), "f")
    if (np.abs(cosine) > 1 + 1e-12).any():
        raise ValueError("Invalid scope cosine")
    enabled = (scores[:, 0] * scores[:, 1] > 0) & (cosine >= threshold)

    # B was presented in a different batch. Verify its admission and actual
    # request ID using its standalone gate, without comparing its logits.
    a = np.arange(512)
    exposure = np.stack([a, mate, a, a, a], axis=1)
    allowed = np.broadcast_to(enabled[exposure][:, None, :], (512, 2, 5))
    access = np.where(allowed, ix[exposure][:, None, :], -1)
    eq(_field(x, "allow", (512, 2, 5), "b"), allowed)
    eq(_field(x, "access", (512, 2, 5), "i"), access)
    eq(_field(x, "requestsRead", (), "iu"), allowed.sum())

    mass = _field(x, "mass", (512, 2, 8), "f")
    eq(mass[~enabled], 0)
    if enabled.any():
        ids, inverse = np.unique(ix[enabled], return_inverse=True)
        expected = _posterior(old, ids, choice)[inverse]
        eq(mass[enabled] == 0, expected == 0)
        np.testing.assert_allclose(mass[enabled], expected, rtol=1e-12, atol=0)

    logits = _field(x, "logits", (512, 2, 5, 2), "f")
    base = _field(x, "base", (512, 2), "f")
    first = _field(x, "first", (512,), "iu")
    after = _field(x, "after", (512, 2), "iu")
    kl = _field(x, "kl", (512, 2), "f")
    timing = _field(x, "timing", (2, 5), "f")
    if any((arr < 0).any() for arr in (first, after, kl, timing)):
        raise ValueError("Negative token ID, divergence, or elapsed time")
    eq(_field(x, "maxDiff", (512, 2, 2), "f"), 0)
    eq(logits[:, :, 0], logits[:, :, 2])
    for bit in (0, 1):
        for arm in (0, 2, 3, 4):
            eq(logits[~enabled, bit, arm], base[~enabled])
        eq(after[~enabled, bit], first[~enabled])
    eq(kl[~enabled], 0)
