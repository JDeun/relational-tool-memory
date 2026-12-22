"""R7758. Independent SVD fit and one-display checks of residual gains."""

import numpy as np
import rtm_repair_memoselective_verify as prior
from rtm_repair_apimemo_verify import _check
from rtm_repair_memocontext_verify import _coeff, _pool
from rtm_repair_memofactor_verify import _ROWS, _WORLDS, _values
from rtm_repair_memokernel_verify import _choices, _truth
from rtm_repair_memopolar_verify import _symmetric


def _unit(h, *, training=False):
    norm = np.linalg.norm(h, axis=1, keepdims=True)
    if training and (norm == 0).any():
        raise ValueError("Empty training question")
    return h / (norm if training else np.maximum(norm, 1e-12))


def _fit(panels, width):
    signs = 1 - 2 * (_WORLDS[:, None, :] ^ _ROWS[None, :, 2:4])
    features = []
    goals = []
    for panel in panels:
        h = _values(panel["h"], (1024, width))
        relation = _values(panel["signals"], (4, 1024, 2, 6))[..., 3:]
        # Unit-normalize each question before averaging its sixteen prompts.
        features.append(_unit(h, training=True).reshape(64, 16, width).mean(1))
        aligned = np.tanh(16 * relation) * signs[..., None]
        goals.append(aligned.reshape(4, 64, 16, 2, 3).mean((0, 2, 3)))
    x = np.concatenate(features)
    y = np.concatenate(goals)
    center = x.mean(0)
    # Solve each ridge problem by a thin SVD instead of the dual Gram matrix.
    u, s, vh = np.linalg.svd(x - center, full_matrices=False)
    shrink = s / (s * s + 0.125)
    coef = vh.T @ (shrink[:, None] * (u.T @ (y - y.mean(0))))
    return center, coef


def _gains(h, center, coef):
    actual = 1 + 0.5 * np.tanh(4 * ((_unit(h) - center) @ coef))
    index = np.arange(1024)
    # Build the two permutations explicitly as source indices. A positive
    # 64-row shift takes its predecessor within the same 512-row domain.
    other = index ^ 512
    local = (index // 512) * 512 + (index - 64) % 512
    return np.stack([actual, np.ones_like(actual), actual[other], actual[local]])


def _check_context(d, m, source, panels, r):
    width = r["h"].shape[-1]
    h = _values(r["h"], (1024, width))
    center, coef = _fit(panels, width)
    archived = d[f"center{m}"]
    if archived.shape not in ((width,), (1, width)):
        raise ValueError("Invalid training center")
    np.testing.assert_allclose(archived.reshape(-1), center, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        _values(d[f"coef{m}"], (width, 3)), coef, atol=1e-10, rtol=0
    )
    gain = _gains(h, center, coef)
    np.testing.assert_allclose(
        _values(r["gain"], (4, 1024, 3)), gain, atol=3e-5, rtol=3e-5
    )
    delta = abs(gain[1:] - gain[0])
    stats = np.stack([delta.mean(-1), delta.max(-1)], axis=-1)
    np.testing.assert_allclose(
        _values(r["weightDifference"], (3, 1024, 2)), stats, atol=3e-5, rtol=3e-5
    )

    f = d["testPhi"].shape[-1]
    phi = _values(d["testPhi"], (64, 2, 2, 2, f))
    b, p = int(d["baseWidth"]), d["oldPhi"].shape[-1]
    if not 0 < b < p < f:
        raise ValueError("Invalid evidence boundaries")
    context = _values(r["frozen_internal_context_weight"], (8, width))
    metric = _values(r["frozen_internal_metric_weight"], (f, 8))
    for key in ("internal_context_weight", "internal_metric_weight"):
        np.testing.assert_array_equal(source[key], r["frozen_" + key])
    # All four gain choices share the original question's context weights,
    # tool evidence and hidden state. Only the three channel scales move.
    evidence = phi[:, :, 0] * (phi[:, :, 1, 0] - phi[:, :, 1, 1])[:, :, None]
    bounds = (0, b, p, f)
    episode = _pool(evidence, np.ones((1, f)), bounds)
    relation = _pool(evidence, _coeff(h, context, metric), bounds)
    weighted = relation[:, None] * gain[None, :, :, None, :]
    primary = np.concatenate((episode, weighted[:, 0]), -1)
    stored = _values(r["contextSignal"], (4, 3, 1024, 2, 3))
    np.testing.assert_allclose(
        _values(r["signals"], (4, 1024, 2, 6)), primary, atol=3e-5, rtol=3e-5
    )
    np.testing.assert_allclose(stored, weighted[:, 1:], atol=3e-5, rtol=3e-5)
    return stored


def _controls(e, r, kernel):
    # As in R7742, use the validated captured precision for threshold decisions.
    logits = _values(r["contextLogits"], (4, 3, 4, 1024, 2))
    gaps = logits[..., 0] - logits[..., 1]
    symmetric = _symmetric(gaps.transpose(2, 0, 3, 1), 0)
    t = 0.5 * np.tanh(16 * e)
    direction = 1 - 2 * _ROWS[:, 4]
    score = np.einsum("wcdi,kij,wcdj->wkdc", t[..., 0, :], kernel, t[..., 1, :])
    score *= direction[None, None, :, None]
    plain = e.sum(-1).prod(-1) * direction
    return np.concatenate(
        [symmetric, score[:, 0], score[:, 1], plain.transpose(0, 2, 1)], -1
    )


def verify(d, weights, training, raw, z, y):
    if (
        len(weights) != 2
        or len(training) != 3
        or any(len(pair) != 2 for pair in training)
    ):
        raise ValueError("Expected two frozen checkpoints and three training pairs")
    margins = _values(z["margins"], (2, 4, 1024, 36))
    vote = np.empty(margins.shape, np.int8)
    shared = dict(z, margins=margins[..., :24])
    vote[..., :24] = prior.decisions(d, training[0], raw, shared)
    for m, r in enumerate(raw):
        e = _check_context(d, m, weights[m], [pair[m] for pair in training], r)
        extra = _controls(e, r, z["kernel"][m])
        saved = margins[m, ..., 24:]
        np.testing.assert_allclose(extra, saved, rtol=0, atol=1e-12)
        vote[m, ..., 24:] = _choices(extra, saved)
    _check({"vote": z["vote"]}, {"vote": vote})
    points = (1 + vote * _truth()[None, :, :, None]) / 2
    by_item = points.reshape(2, 4, 64, 2, 8, 36).mean((1, 4))
    result = {
        "overall": by_item.mean((1, 2)),
        "groups": by_item.reshape(2, 16, 4, 2, 36).mean((2, 3)),
        "language": by_item.mean(1),
        "domain": by_item.reshape(2, 2, 32, 2, 36).mean((2, 3)),
    }
    _check({key: y[key] for key in result}, result)
    return result


def report():
    import rtm_repair_memoresidual_data as src

    io, pins = src.io, src.PINS
    weights = []
    for n, m in enumerate(src.MODELS, 7672):
        source = io.load(src.base.file(n, m), pins[n])
        weights.append(
            {
                k: source[k]
                for k in ("internal_context_weight", "internal_metric_weight")
            }
        )
        del source
    training = []
    for panel, n in (
        (src.previous.previous.previous, 7705),
        (src.previous.previous, 7720),
        (src.previous, 7738),
    ):
        pair = []
        keys = ("h", "signals", "logits") if n == 7705 else ("h", "signals")
        for j, m in enumerate(src.MODELS, n):
            archive = io.load(panel.file(j, m), pins[j])
            pair.append({k: archive[k] for k in keys})
            del archive
        training.append(pair)
    d = io.load(src.DEST, pins[7753])
    raw = [io.load(src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7754)]
    z = io.load(src.file(7756, "policy"), pins[7756])
    y = io.load(src.file(7757, "score"), pins[7757])
    return {
        "run": 7758,
        "registration": src.REG,
        "sources": [
            pins[n]
            for n in (
                7672,
                7673,
                7705,
                7706,
                7720,
                7721,
                7738,
                7739,
                7753,
                7754,
                7755,
                7756,
                7757,
            )
        ],
        "layout": "Refit both residual maps from 192 prior tasks by thin SVD. Rebuild all four channel scalings, validate isolated feature changes, and recount 36 individual readouts.",
    }, verify(d, weights, training, raw, z, y)


if __name__ == "__main__":
    import rtm_repair_memoresidual_data as src

    src.io.save(src.file(7758, "verify"), *report())
