"""R7776. Refit the ten edit features and audit the additive relation writes."""

import numpy as np
import rtm_repair_memoselective_verify as prior
from rtm_repair_apimemo_verify import _check
from rtm_repair_memocontext_verify import _coeff, _pool
from rtm_repair_memofactor_verify import _ROWS, _WORLDS, _values
from rtm_repair_memokernel_verify import _choices, _truth
from rtm_repair_memoresidual_verify import _controls


def _refit(training):
    x = _values(training, (4, 64, 2, 2, 10)).reshape(1024, 10)
    # Each historical version chooses its corresponding canonical answer.
    # Ten unit penalty rows impose ridge coefficient one, with no intercept.
    design = np.vstack((x, np.eye(10)))
    label = np.concatenate((np.tile([1.0, -1.0], 512), np.zeros(10)))
    coef, _, rank, _ = np.linalg.lstsq(design, label, rcond=None)
    if rank != 10 or not np.isfinite(coef).all():
        raise ArithmeticError("Malformed edit regression")
    return coef


def _predictions(d):
    coef = _refit(d["training"])
    np.testing.assert_allclose(_values(d["coef"], (10,)), coef, rtol=0, atol=1e-10)
    edit = _values(d["edit"], (64, 2, 2, 10))
    parts = np.stack((edit[..., :6] @ coef[:6], edit[..., 6:] @ coef[6:]), -1)
    # Orient the observed side once. The final answer flip must not enter
    # the per-tool additions or the choice of which historical record to read.
    scores = np.empty((4, 1024, 2, 2))
    for w, rules in enumerate(_WORLDS):
        for side, version in enumerate(rules):
            chosen = parts[_ROWS[:, 0], side, version]
            scores[w, :, side] = chosen * (1 - 2 * _ROWS[:, side + 2, None])
    direct = np.clip(scores.sum(-1), -1, 1).prod(-1) * (1 - 2 * _ROWS[:, 4])
    return scores, direct


def _check_context(d, source, r, parts):
    if "editCoef" in r:
        np.testing.assert_array_equal(r["editCoef"], d["coef"].astype(np.float32))
    width = r["h"].shape[-1]
    h = _values(r["h"], (1024, width))
    f = d["testPhi"].shape[-1]
    phi = _values(d["testPhi"], (64, 2, 2, 2, f))
    b, p = int(d["baseWidth"]), d["oldPhi"].shape[-1]
    if not 0 < b < p < f:
        raise ValueError("Invalid evidence boundaries")
    context = _values(r["frozen_internal_context_weight"], (8, width))
    metric = _values(r["frozen_internal_metric_weight"], (f, 8))
    for key in ("internal_context_weight", "internal_metric_weight"):
        np.testing.assert_array_equal(source[key], r["frozen_" + key])
    evidence = phi[:, :, 0] * (phi[:, :, 1, 0] - phi[:, :, 1, 1])[:, :, None]
    bounds = (0, b, p, f)
    episode = _pool(evidence, np.ones((1, f)), bounds)
    relation = _pool(evidence, _coeff(h, context, metric), bounds)
    np.testing.assert_allclose(
        _values(r["editLogit"], (4, 1024, 2, 2)), parts, atol=3e-5, rtol=3e-5
    )
    # Clip independently for each ablation. The primary clips only after
    # combining the text and numeric logits, then shifts all three channels.
    primary = relation + 0.08 * np.clip(parts.sum(-1, keepdims=True), -1, 1)
    text = relation + 0.08 * np.clip(parts[..., :1], -1, 1)
    numeric = relation + 0.08 * np.clip(parts[..., 1:], -1, 1)
    stored = _values(r["contextSignal"], (4, 3, 1024, 2, 3))
    np.testing.assert_allclose(
        _values(r["signals"], (4, 1024, 2, 6)),
        np.concatenate([episode, primary], -1),
        atol=3e-5,
        rtol=3e-5,
    )
    np.testing.assert_allclose(
        stored, np.stack([relation, text, numeric], 1), atol=3e-5, rtol=3e-5
    )
    return stored


def verify(d, weights, oldraw, raw, z, y):
    if len(weights) != 2:
        raise ValueError("Expected two frozen checkpoints")
    margins = _values(z["margins"], (2, 4, 1024, 37))
    scores, direct = _predictions(d)
    vote = np.empty(margins.shape, np.int8)
    shared = dict(z, margins=margins[..., :24])
    vote[..., :24] = prior.decisions(d, oldraw, raw, shared)
    for m, (source, r) in enumerate(zip(weights, raw, strict=True)):
        e = _check_context(d, source, r, scores)
        extra = _controls(e, r, z["kernel"][m])
        saved = margins[m, ..., 24:36]
        np.testing.assert_allclose(extra, saved, atol=1e-12, rtol=0)
        vote[m, ..., 24:36] = _choices(extra, saved)
        np.testing.assert_allclose(direct, margins[m, ..., 36], atol=1e-10, rtol=0)
        vote[m, ..., 36] = _choices(direct, margins[m, ..., 36])
    _check({"vote": z["vote"]}, {"vote": vote})
    points = (1 + vote * _truth()[None, :, :, None]) / 2
    by_item = points.reshape(2, 4, 64, 2, 8, 37).mean((1, 4))
    result = {
        "overall": by_item.mean((1, 2)),
        "groups": by_item.reshape(2, 16, 4, 2, 37).mean((2, 3)),
        "language": by_item.mean(1),
        "domain": by_item.reshape(2, 2, 32, 2, 37).mean((2, 3)),
    }
    _check({key: y[key] for key in result}, result)
    return result


def report():
    import rtm_repair_memoeditmap_data as src
    import rtm_repair_memopolar_data as old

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
    oldraw = [io.load(old.file(n, m), pins[n]) for n, m in enumerate(old.MODELS, 7705)]
    d = io.load(src.DEST, pins[7771])
    raw = [io.load(src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7772)]
    z = io.load(src.file(7774, "policy"), pins[7774])
    y = io.load(src.file(7775, "score"), pins[7775])
    return {
        "run": 7776,
        "registration": src.REG,
        "sources": [
            pins[n] for n in (7672, 7673, 7705, 7706, 7771, 7772, 7773, 7774, 7775)
        ],
        "layout": "Refit the ten edit features using augmented least squares. Check independent tool versions, text and numeric contributions, clipped relation shifts and all 37 individual choices and accuracy breakdowns.",
    }, verify(d, weights, oldraw, raw, z, y)


if __name__ == "__main__":
    import rtm_repair_memoeditmap_data as src

    src.io.save(src.file(7776, "verify"), *report())
