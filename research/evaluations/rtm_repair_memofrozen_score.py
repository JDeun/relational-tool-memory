"""R7525. Prespecified transfer and model-specific advantage on new styles."""

import numpy as np
import rtm_repair_memofrozen_policy as p
from rtm_repair_memoabstain_score import evaluate as gate
from rtm_repair_memobind_score import exact, holm

io, PINS, src = p.io, p.PINS, p.src
DEST = src.file(7525, "score")
LOCK = "354cd31274ab118c9c98215d77bb473800810f5ece85de2b99ca6e41e8818867"
COMMIT = "54e9d162d0efb8246bffe5a5cc775e3cfaf7971d"


def evaluate(z):
    v, x = z["votes"], z["paths"]
    if any(
        t.shape != (2, 32, 2, 2, 2, 2, 2, 16)
        or t.dtype.kind != "i"
        or not np.isin(t, (-1, 0, 1)).all()
        for t in (v, x)
    ) or not np.array_equal(z["methods"], p.METHODS):
        raise ValueError("Unexpected readers")
    result = gate({**z, "read": x[..., [0, 4, 5]]})
    copy = np.array([1, -1], np.int8)[:, None, None]
    if not np.array_equal(v, np.where(z["use"][..., None, None, None], x, copy)):
        raise ValueError("Unexpected fallback")
    key = np.where(np.eye(2, dtype=bool)[:, :, None, None], [1, -1], copy[..., 0])
    points = 1 + v * key[..., None]
    lang = points.mean((1, 3, 4, 5, 6)) / 2
    per = points.sum((2, 3, 4, 5, 6))
    acc = per.sum(1) / 2048
    np.testing.assert_array_equal(acc[:, [0, 4, 5]], result["accuracy"][..., 0])
    pairs = per.reshape(2, 2, 16, 16).sum(1)
    diff = pairs[..., :1] - np.concatenate(
        (pairs[..., 1:6], np.full((2, 16, 1), 96)), axis=2
    )
    pv = np.apply_along_axis(exact, 1, diff) / 65536.0
    adj = holm(pv)
    gains = diff.sum(1) / 2048
    bylang = lang[..., :1] - np.concatenate(
        (lang[..., 1:6], np.full((2, 2, 1), 0.75)), axis=2
    )
    passed = (adj <= 0.05) & (gains >= 0.02) & (bylang > 0).all(1)
    fn = x.reshape(2, 32, 2, 4, 2, 2, 16)[:, :, :, [0, 3]]
    earned = (1 + fn * np.array([1, -1])[:, None]) / 2
    return {
        **result,
        "gains": gains,
        "p": pv,
        "adjusted": adj,
        "passed": passed,
        "function": earned.mean((1, 2, 3, 4, 5)),
        "allReaders": acc,
        "perLanguage": lang,
        "paired": diff,
        "sufficientUse": (result["counts"] >= 8).all(1),
    }


def report():
    if LOCK != PINS[7524]:
        raise ValueError("Unfrozen paths")
    return {
        "run": 7525,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "R7519 metrics for internal, direct and cosine. Paired comparisons versus off, single, external, learned direct, cosine, always copy. Sixteen styles. R7506 reader positions for ungated function rows, allReaders and perLanguage.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
