"""R7782. Independent fixed-reference readouts and cancellation accounting."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofactor_verify import _ROWS, _WORLDS, _values
from rtm_repair_memopolar_verify import _symmetric

_ANCHOR = np.full(3, 0.25)
_EPS = 1e-12


def _edit(d):
    x = _values(d["edit"], (64, 2, 2, 10))
    coef = _values(d["coef"], (10,))
    prediction = np.clip(x @ coef, -1, 1)
    signs = 1 - 2 * _ROWS[:, 2:4]
    out = np.empty((4, 1024, 2))
    for w, (left, right) in enumerate(_WORLDS):
        pair = np.column_stack((prediction[:, 0, left], prediction[:, 1, right]))
        out[w] = pair[_ROWS[:, 0]] * signs
    return out


def _contrast(logits, shape):
    trace = _values(logits, shape)
    gap = trace[..., 0] - trace[..., 1]
    return _symmetric(np.moveaxis(gap, -2, 0), 0)


def _mimic(e, kernel):
    # The real tool occupies its trained side of the bilinear readout.
    # No final-answer reversal enters either of these two decisions.
    t = 0.5 * np.tanh(16 * e)
    left = t[:, :, 0] @ (kernel @ _ANCHOR)
    right = t[:, :, 1] @ (_ANCHOR @ kernel)
    return np.stack((left, right), -1)


def decisions(d, raw, ref, model):
    if len(raw) != 2 or len(model) != 2:
        raise ValueError("Expected both backbones")
    edit = _edit(d)
    kernels = _values(ref["kernel"], (2, 2, 3, 3))
    margins = np.empty((2, 4, 1024, 2, 8))
    for m, (r, capture) in enumerate(zip(raw, model, strict=True)):
        if "reference" in capture:
            direction = np.asarray(r["frozen_internal_direction"])
            if direction.ndim != 2 or direction.shape[0] != 6:
                raise ValueError("Expected six frozen directions")
            anchor = _ANCHOR @ _values(direction, direction.shape)[3:]
            np.testing.assert_allclose(
                capture["reference"], anchor, atol=3e-6, rtol=3e-6
            )
        a = _contrast(capture["anchored"], (4, 2, 2, 4, 1024, 2))
        neutral = _contrast(capture["neutral"], (4, 2, 4, 1024, 2))
        if np.any(abs(neutral) > _EPS):
            raise ValueError("Nonzero interaction with zero reference")
        margins[m, ..., :2] = a.transpose(0, 3, 2, 1)
        new = _values(r["signals"], (4, 1024, 2, 6))[..., 3:]
        old = _values(r["contextSignal"], (4, 3, 1024, 2, 3))[:, 0]
        for k, e in enumerate((new, old)):
            margins[m, ..., 2 + k] = e.sum(-1)
            margins[m, ..., 4 + k] = _mimic(e, kernels[m, 0])
        margins[m, ..., 6] = edit
        margins[m, ..., 7] = neutral.transpose(0, 2, 1)
    if not np.isfinite(margins).all():
        raise ValueError("Nonfinite fixed-reference margins")
    # Change the other tool's *past* result, holding the prompt fixed.
    for side in (0, 1):
        peer = np.arange(4) ^ (1 << side)
        own = margins[:, :, :, side, :]
        np.testing.assert_allclose(own, own[:, peer], atol=_EPS, rtol=0)
    vote = np.where(abs(margins) <= _EPS, 0, np.sign(margins)).astype(np.int8)
    return {"vote": vote, "margins": margins}


def recount(vote, reference):
    if (
        reference.shape != (2, 4, 1024, 37)
        or reference.dtype.kind != "i"
        or not np.isin(reference[..., 0], (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid joint reference decision")
    signs = 1 - 2 * (_WORLDS[:, None, :] ^ _ROWS[None, :, 2:4])
    # A tied side earns one half-point. Products of the two integers give
    # quarter-points under independent tie breaking.
    correct = 1 + vote * signs[None, ..., None]
    left, right = correct[:, :, :, 0], correct[:, :, :, 1]
    both = left * right
    neither = (2 - left) * (2 - right)
    points = np.stack((left + right, both, neither, both + neither), -1)
    groups = points.reshape(2, 4, 16, 64, 8, 4).mean((1, 3)) / 4
    overall = points.mean((1, 2)) / 4
    np.testing.assert_array_equal(groups.mean(1), overall)
    # Restore the displayed A/B ordering only for comparison to joint S.
    signed = vote.prod(axis=3) * (1 - 2 * _ROWS[:, 4, None])
    agreement = (signed == reference[..., 0, None]).mean((1, 2))
    return {"groups": groups, "overall": overall, "agreement": agreement}


def verify(d, raw, ref, model, z, y):
    fresh = decisions(d, raw, ref, model)
    _check({k: z[k] for k in fresh}, fresh)
    result = recount(fresh["vote"], np.asarray(ref["vote"]))
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memoeditmap_data as base
    import rtm_repair_memofixedref_data as src
    import rtm_repair_memofixedref_policy as p

    io, pins = p.io, p.PINS
    d = io.load(base.DEST, pins[7771])
    raw = [io.load(base.file(n, m), pins[n]) for n, m in enumerate(base.MODELS, 7772)]
    ref = io.load(base.file(7774, "policy"), pins[7774])
    d0 = io.load(src.file(7777, "data"), pins[7777])
    np.testing.assert_array_equal(d0["anchor"], _ANCHOR)
    model = [io.load(src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7778)]
    z = io.load(src.file(7780, "policy"), pins[7780])
    y = io.load(src.file(7781, "score"), pins[7781])
    return {
        "run": 7782,
        "registration": src.REG,
        "sources": [
            pins[n] for n in (7771, 7772, 7773, 7774, 7777, 7778, 7779, 7780, 7781)
        ],
        "layout": "Reconstruct eight decisions per tool with a fixed reference. Verify quarter-point counts for simultaneous successes, double errors and parity, and compare each composed decision to the same internal joint readout.",
    }, verify(d, raw, ref, model, z, y)


if __name__ == "__main__":
    import rtm_repair_memofixedref_data as src
    import rtm_repair_memofixedref_policy as p

    p.io.save(src.file(7782, "verify"), *report())
