"""R7446. Reconstruct conditional memory use and verify all twelve comparisons."""

import numpy as np
import rtm_repair_memofallback_policy as p
from rtm_repair_apimemo_verify import _check, _holm, _tail

io, PINS = p.io, p.PINS
DEST = p.file(7446, "verify")


def decisions(f):
    """Re-evaluate the gate from the two individual similarity margins."""
    margin = f["margin"]
    if margin.shape != (2, 32, 2, 2, 17) or not np.isfinite(margin).all():
        raise ValueError("Invalid source margins")
    a, b = margin[..., 13], margin[..., 14]
    np.testing.assert_array_equal(margin[..., 15], (a + b) / 2)
    sign = np.zeros_like(margin, dtype=np.int8)
    sign[margin > 1e-12] = 1
    sign[margin < -1e-12] = -1
    np.testing.assert_array_equal(sign, f["votes"])
    agree_a = (a > 1e-12) & (b > 1e-12)
    agree_b = (a < -1e-12) & (b < -1e-12)
    use = ~(agree_a | agree_b)
    vote = np.stack([sign[..., k] for k in (4, 15, 1, 2, 3, 5, 0)], axis=-1)
    vote[agree_a] = 1
    vote[agree_b] = -1
    if f["passed"].shape != (2,) or f["passed"].dtype.kind != "b":
        raise ValueError("Missing physical status for a backbone")
    return {
        "vote": vote,
        "use": use,
        "passed": f["passed"],
        "threshold": np.array([0.01] * 6),
    }


def rebuild(z):
    """Count gains and losses per decision before grouping the paired outcomes."""
    vote = z["vote"]
    correct = vote == np.array([1, -1])[:, None]
    credit = np.where(vote == 0, 1, 2 * correct)
    score = credit.sum((2, 3))
    lang = credit.sum((1, 3)) / 128
    delta = credit - credit[..., 1:2]
    fixed = delta.clip(min=0).sum((1, 2, 3))
    lost = (-delta).clip(min=0).sum((1, 2, 3))
    calls = np.zeros((2, 7), dtype=np.int64)
    for model, mask in enumerate(z["use"]):
        calls[model, :] = 2 * np.count_nonzero(mask)
    calls[:, 1] = 0
    diff = np.stack([score[..., 0] - score[..., i] for i in range(1, 7)], axis=2)
    omitted = np.stack(
        [np.delete(diff, j, axis=1).mean(1) / 8 for j in range(32)], axis=1
    )
    exceed = np.array(
        [[_tail(col) for col in model.T] for model in diff], dtype=np.int64
    )
    adjusted = _holm(exceed)
    valid = np.empty((2, 6), dtype=bool)
    for m, c in np.ndindex(valid.shape):
        valid[m, c] = (
            z["passed"][m]
            and diff[m, :, c].sum() >= 256 * 0.01
            and np.all(omitted[m, :, c] > 0)
            and np.all(lang[m, :, 0] > lang[m, :, c + 1])
            and adjusted[m, c] <= 0.05
        )
    return {
        "score": score,
        "lang": lang,
        "fixed": fixed,
        "lost": lost,
        "calls": calls,
        "diff": diff,
        "omitted": omitted,
        "exceed": exceed,
        "adjusted": adjusted,
        "valid": valid,
    }


def report():
    import rtm_repair_memofallback_score as s

    z = decisions(io.load(p.base.DEST, PINS[7438]))
    _check(io.load(p.DEST, PINS[7444]), z)
    y = rebuild(z)
    _check(io.load(s.DEST, PINS[7445]), y)
    return {
        "run": 7446,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7438, 7444, 7445)],
        "layout": "Reconstruct routing from paired margins, verify all query costs and decision changes, then recheck the twelve paired tests with joint Holm adjustment.",
    }, {k: y[k] for k in ("fixed", "lost", "calls", "adjusted", "valid")}


if __name__ == "__main__":
    io.save(DEST, *report())
