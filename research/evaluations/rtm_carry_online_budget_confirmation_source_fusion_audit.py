"""R5676. Recompute writes, controls and logits from the archived FP64 arrays."""

from itertools import product
from numbers import Integral

import numpy as np
from rtm_carry_online_budget_confirmation_source_fusion_gates import ARMS, LAYOUTS

CASES = tuple(product(range(4), range(2), range(2), range(2)))
SEEDS = (567400, 567401, 567402)
# In lexicographic (kind, A0, relation, C0) order these bits toggle r and A0.
SWAP = np.arange(len(CASES)) ^ 2
SHAM = np.arange(len(CASES)) ^ 4
TOL = 1e-8


def _check(observed, expected, label):
    error = float(np.max(np.abs(observed - expected)))
    if not error <= TOL:
        raise ValueError(f"{label} error {error} exceeds {TOL}")
    return error


def _normalize(x):
    center = x[0].mean(0)
    rms = np.sqrt(np.mean((x[0] - center) ** 2))
    if not 0 < rms < np.inf:
        raise ValueError("Expected a nondegenerate base memory channel")
    return (x - center) / rms, center, rms


def verify(v, seed_index):
    """Validate one seed. Actual backbone features still require the live audit."""
    if (
        not isinstance(seed_index, Integral)
        or isinstance(seed_index, bool)
        or seed_index not in range(3)
    ):
        raise ValueError("Expected a fusion seed index in 0..2")
    for key, expected in (
        ("cases", CASES),
        ("seeds", SEEDS),
        ("arms", ARMS),
        ("layouts", LAYOUTS),
    ):
        if not np.array_equal(v[key], expected):
            raise ValueError(f"Unexpected {key} ordering")

    def field(name, shape):
        x = np.asarray(v[f"s{seed_index}_{name}"])
        if x.shape != shape or x.dtype != np.float64 or not np.isfinite(x).all():
            raise ValueError(f"Expected finite FP64 {name} with shape {shape}")
        return x

    e = field("experience", (5, 32, 32))
    r = field("relation", (5, 32, 32))
    original = field("original", (5, 32))
    center = field("center", (2, 32))
    scale = field("scale", (2,))
    params = field("params", (5, 545))
    writes = field("writes", (5, 5, 32, 8, 2))
    h = field("features", (5, 9, 32, 16))
    p = field("probabilities", (5, 9, 32))
    history = field("loss", (5, 96, 2))
    if not (scale > 0).all() or (history < 0).any():
        raise ValueError(
            "Expected positive channel scales and nonnegative BCE and gradient norms"
        )
    if any(not ((0 <= a) & (a <= 1)).all() for a in (original, p)):
        raise ValueError("Invalid risk probability")

    identity_errors = []
    for x in (e, r, original):
        identity_errors.extend(
            (
                _check(x[1], x[0], "duplicate"),
                _check(x[3], x[0, SWAP], "corrupt"),
                _check(x[4], x[0], "restore"),
                _check(x[:, SHAM], x, "sham"),
            )
        )
    identity_errors.append(_check(e[:, SWAP], e, "fixed experience"))
    experience, mu, sx = _normalize(e)
    relation, nu, sy = _normalize(r)
    normalization = max(
        _check(center, np.stack((mu, nu)), "base means"),
        _check(scale, np.array([sx, sy]), "base scales"),
    )
    z = np.empty((5, 9, 32, 8, 2))
    for j, row in enumerate(params):
        second = experience if ARMS[j] == "individual" else relation
        z[:, j, ..., 0] = 0.15 * np.tanh(experience @ row[:256].reshape(32, 8))
        z[:, j, ..., 1] = 0.15 * np.tanh(second @ row[256:512].reshape(32, 8))
    write_error = _check(writes, z[:, :5], "learned writes")
    z[:, 5:] = z[:, :1]
    z[:, 6, ..., 1] = 0.0
    z[:, 7, ..., 1] = z[:, 0, ..., 1][:, SWAP]
    z[:, 8, ..., 1] = z[:, 0, ..., 1][:, SHAM]

    a, b = (z[:, 3] / 0.1).transpose(3, 0, 1, 2)
    direct = np.concatenate((a * b, (a + b) / np.sqrt(2)), axis=-1)
    errors = {
        "channelMax": max(identity_errors),
        "normalizationMax": normalization,
        "writeMax": write_error,
        "directMax": _check(h[:, 3], direct, "direct features"),
        "additiveMax": _check(h[:, 5], 0.0, "additive features"),
        "removedMax": _check(h[:, 6], 0.0, "relation-removed features"),
    }
    for j, perm in ((7, SWAP), (8, SHAM)):
        # Experience is invariant in each pair, so the frozen reader must
        # return the same interaction as in the corresponding donor case.
        errors[ARMS[j] + "Max"] = max(
            _check(z[:, j], writes[:, 0, perm], "transplanted writes"),
            _check(h[:, j], h[:, 0, perm], "transplanted interaction"),
        )

    # The final four controls all share the hidden head. Each of the eight
    # main-effect pairs is interleaved experience first, then relation.
    heads = params[[0, 1, 2, 3, 4, 0, 0, 0, 0], 512:]
    main = z.reshape(5, 9, 32, 16) / 0.1
    logits = (
        np.einsum("laci,ai->lac", main, heads[:, :16])
        + np.einsum("laci,ai->lac", h, heads[:, 16:32])
        + heads[None, :, 32, None]
    )
    if not np.isfinite(logits).all():
        raise ArithmeticError("Nonfinite reconstructed logit")
    with np.errstate(under="ignore"):
        expected = np.exp(-np.logaddexp(0.0, -logits))
    errors["probabilityMax"] = _check(p, expected, "risk forecast")
    return {
        **errors,
        "maximum": max(errors.values()),
        "lossStart": history[:, 0, 0].tolist(),
        "lossEnd": history[:, -1, 0].tolist(),
        "preclipMax": history[:, :, 1].max(1).tolist(),
    }
