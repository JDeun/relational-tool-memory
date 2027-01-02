"""R7742. Reconstruct context substitutions, evidence and one-display readouts."""

from itertools import pairwise

import numpy as np
import rtm_repair_memoselective_verify as prior
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofactor_verify import _ROWS, _WORLDS, _values
from rtm_repair_memokernel_verify import _choices, _truth


def _coeff(h, context, metric):
    scale = np.sqrt(np.maximum(1e-12, np.mean(h * h, axis=1, keepdims=True)))
    code = np.tanh((h / scale) @ context.T)
    return 1 + 0.5 * np.tanh(code @ metric.T)


def _pool(evidence, coeff, bounds):
    # Keep the canonical candidate order until after reduction. Flatten
    # only the display dimension, preserving the separate observed rules.
    pooled = np.empty((64, 16, 2, 2, 3))
    for k, (a, b) in enumerate(pairwise(bounds)):
        v = evidence[..., a:b]
        if len(coeff) == 1:
            pooled[..., k] = (v * coeff[0, a:b]).sum(-1)[:, None]
        else:
            weights = coeff[:, a:b].reshape(64, 16, b - a)
            pooled[..., k] = np.einsum("isrf,idf->idsr", v, weights)
    display = pooled.reshape(1024, 2, 2, 3) * (1 - 2 * _ROWS[:, 2:4, None, None])
    return np.stack([display[:, [0, 1], world, :] for world in _WORLDS])


def _check_context(d, source, r):
    f = d["testPhi"].shape[-1]
    phi = _values(d["testPhi"], (64, 2, 2, 2, f))
    b, p = int(d["baseWidth"]), d["oldPhi"].shape[-1]
    if not 0 < b < p < f:
        raise ValueError("Invalid three feature blocks")
    bounds = (0, b, p, f)
    width = r["h"].shape[-1]
    h = _values(r["h"], (1024, width))
    previous = _values(source["h"], (1024, width))
    context = _values(r["frozen_internal_context_weight"], (8, width))
    metric = _values(r["frozen_internal_metric_weight"], (f, 8))
    for key in ("internal_context_weight", "internal_metric_weight"):
        if key in source:
            np.testing.assert_array_equal(source[key], r["frozen_" + key])
    # Only the metric input moves. The tool evidence stays attached to
    # its own question even in the 32-task cross-domain permutation.
    delta = phi[:, :, 1, 0] - phi[:, :, 1, 1]
    evidence = phi[:, :, 0] * delta[:, :, None]
    actual = _coeff(h, context, metric)
    center = previous.mean(axis=0, keepdims=True).astype(np.float32).astype(np.float64)
    mean = _coeff(center, context, metric)
    shifted = actual[np.arange(1024) ^ 512]
    if "weightDifference" in r:
        differences = []
        for control in (1, mean, shifted):
            delta = abs(actual - control)
            differences.append(np.stack([delta.mean(1), delta.max(1)], axis=-1))
        np.testing.assert_allclose(
            _values(r["weightDifference"], (3, 1024, 2)),
            np.stack(differences),
            atol=3e-5,
            rtol=3e-5,
        )
    episode = _pool(evidence, np.ones((1, f)), bounds)
    weighted = _pool(evidence, actual, bounds)
    controls = np.stack(
        (episode, _pool(evidence, mean, bounds), _pool(evidence, shifted, bounds)),
        axis=1,
    )
    original = _values(r["signals"], (4, 1024, 2, 6))
    stored = _values(r["contextSignal"], (4, 3, 1024, 2, 3))
    np.testing.assert_allclose(
        original, np.concatenate([episode, weighted], -1), atol=3e-5, rtol=3e-5
    )
    np.testing.assert_allclose(stored, controls, atol=3e-5, rtol=3e-5)
    return stored


def _controls(d, source, r, kernel):
    # After validating the independently reconstructed evidence, use the
    # original capture's precision when resolving near-zero margins.
    e = _check_context(d, source, r)
    logits = _values(r["contextLogits"], (4, 3, 4, 1024, 2))
    g = logits[..., 0] - logits[..., 1]
    symmetric = (g[:, :, 0] - g[:, :, 1] - g[:, :, 2] + g[:, :, 3]) / 4
    t = 0.5 * np.tanh(16 * e)
    direction = 1 - 2 * _ROWS[:, 4]
    score = np.einsum("wcdi,kij,wcdj->wkdc", t[..., 0, :], kernel, t[..., 1, :])
    score *= direction[None, None, :, None]
    raw = e.sum(-1).prod(-1) * direction
    return np.concatenate(
        (
            symmetric.transpose(0, 2, 1),
            score[:, 0],
            score[:, 1],
            raw.transpose(0, 2, 1),
        ),
        axis=-1,
    )


def verify(d, weights, oldraw, raw, z, y):
    if len(weights) != 2:
        raise ValueError("Expected two frozen checkpoints")
    margins = _values(z["margins"], (2, 4, 1024, 36))
    shared = dict(z, margins=margins[..., :24])
    vote = np.empty(margins.shape, np.int8)
    vote[..., :24] = prior.decisions(d, oldraw, raw, shared)
    for m, (source, r) in enumerate(zip(weights, raw, strict=True)):
        extra = _controls(d, source, r, z["kernel"][m])
        saved = margins[m, ..., 24:]
        np.testing.assert_allclose(extra, saved, rtol=0, atol=1e-12)
        vote[m, ..., 24:] = _choices(extra, saved)
    _check({"vote": z["vote"]}, {"vote": vote})
    credit = (1 + vote * _truth()[None, :, :, None]) / 2
    by_item = credit.reshape(2, 4, 64, 2, 8, 36).mean((1, 4))
    result = {
        "overall": by_item.mean((1, 2)),
        "groups": by_item.reshape(2, 16, 4, 2, 36).mean((2, 3)),
        "language": by_item.mean(1),
        "domain": by_item.reshape(2, 2, 32, 2, 36).mean((2, 3)),
    }
    _check({key: y[key] for key in result}, result)
    return result


def report():
    import rtm_repair_memocontext_data as src
    import rtm_repair_memopolar_data as old

    io, pins = src.io, src.PINS
    d = io.load(src.DEST, pins[7737])
    weights = [
        io.load(src.base.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7672)
    ]
    oldraw = [io.load(old.file(n, m), pins[n]) for n, m in enumerate(old.MODELS, 7705)]
    raw = [io.load(src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7738)]
    z = io.load(src.file(7740, "policy"), pins[7740])
    y = io.load(src.file(7741, "score"), pins[7741])
    return {
        "run": 7742,
        "registration": src.REG,
        "sources": [
            pins[n] for n in (7672, 7673, 7705, 7706, 7737, 7738, 7739, 7740, 7741)
        ],
        "layout": "Recompute three-channel evidence from frozen metric weights for the original, zero, prior-mean and shifted contexts. Verify all 36 choices and accuracy breakdowns.",
    }, verify(d, weights, oldraw, raw, z, y)


if __name__ == "__main__":
    import rtm_repair_memocontext_data as src

    src.io.save(src.file(7742, "verify"), *report())
