"""R7724. Independent single-display choices and old-panel kernel fits."""

import numpy as np
import rtm_repair_memochannel_verify as channel
import rtm_repair_memopolar_verify as polar
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofactor_verify import _ROWS, _values
from rtm_repair_memokernel_verify import _choices, _ridge, _truth


def _design(r):
    e = _values(r["signals"], (4, 1024, 2, 6))[..., 3:]
    left, right = (0.5 * np.tanh(16 * e)).transpose(2, 0, 1, 3)
    signed = right * (1 - 2 * _ROWS[:, 4, None])
    return (left[..., :, None] * signed[..., None, :]).reshape(4096, 9)


def _fit(old):
    # Use only R7705/6 observations and the earlier display targets.
    trace = _values(old["logits"], (4, 25, 1024, 2))
    gap = trace[..., 0] - trace[..., 1]
    mimic = polar._symmetric(gap.transpose(1, 0, 2), 16)
    targets = np.column_stack((mimic.ravel(), _truth().ravel()))
    return _ridge(_design(old), targets).T.reshape(2, 3, 3)


def decisions(d, oldraw, raw, z):
    if len(oldraw) != 2 or len(raw) != 2:
        raise ValueError("Expected two backbones for both panels")
    kernels = _values(z["kernel"], (2, 2, 3, 3))
    margins = _values(z["margins"], (2, 4, 1024, 24))
    vote = np.empty(margins.shape, np.int8)
    # R7709 has the same first 17 formulas. Present it only the shared
    # trace columns. The new condition uses four additional passes.
    shared = [dict(r, logits=r["logits"][:, :25]) for r in raw]
    vote[..., :17] = polar.decisions(d, shared)[..., :17]
    vote[..., 20:] = channel.decisions(raw)["vote"][..., 1:]
    for m, (old, new) in enumerate(zip(oldraw, raw, strict=True)):
        trace = _values(new["logits"], (4, 29, 1024, 2))
        gap = trace[..., 0] - trace[..., 1]
        extra = polar._symmetric(gap.transpose(1, 0, 2), 25)
        vote[m, ..., 17] = np.where(abs(extra) <= 1e-12, 0, np.sign(extra))
        fitted = _fit(old)
        np.testing.assert_allclose(kernels[m], fitted, rtol=0, atol=1e-8)
        test = _design(new)
        prediction = (test @ fitted.reshape(2, 9).T).reshape(4, 1024, 2)
        saved = margins[m, ..., 18:20]
        vote[m, ..., 18:20] = _choices(prediction, saved)
    return vote


def recount(vote):
    points = 1 + vote * _truth()[None, :, :, None]
    # World, family, item within family, language, and eight displays.
    by_case = points.reshape(2, 4, 16, 4, 2, 8, 24)
    groups = by_case.mean((1, 3, 4, 5)) / 2
    language = by_case.mean((1, 2, 3, 5)) / 2
    domain = points.reshape(2, 4, 2, 512, 24).mean((1, 3)) / 2
    overall = points.mean((1, 2)) / 2
    for breakdown in (groups, language, domain):
        np.testing.assert_array_equal(breakdown.mean(1), overall)
    return {
        "overall": overall,
        "groups": groups,
        "language": language,
        "domain": domain,
    }


def verify(d, oldraw, raw, z, y):
    vote = decisions(d, oldraw, raw, z)
    _check({"vote": z["vote"]}, {"vote": vote})
    result = recount(vote)
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memopolar_data as old
    import rtm_repair_memoselective_data as src

    io, pins = src.io, src.PINS
    d = io.load(src.DEST, pins[7719])
    oldraw = [io.load(old.file(n, m), pins[n]) for n, m in enumerate(old.MODELS, 7705)]
    raw = [io.load(src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7720)]
    z = io.load(src.file(7722, "policy"), pins[7722])
    y = io.load(src.file(7723, "score"), pins[7723])
    return {
        "run": 7724,
        "registration": src.REG,
        "sources": [pins[n] for n in (7705, 7706, 7719, 7720, 7721, 7722, 7723)],
        "layout": "Reconstruct twenty-four one-display choices. Fit both three-channel kernels on the previous panel by augmented least squares. Verify held-out margins and accuracies by family, language and domain.",
    }, verify(d, oldraw, raw, z, y)


if __name__ == "__main__":
    import rtm_repair_memoselective_data as src

    src.io.save(src.file(7724, "verify"), *report())
