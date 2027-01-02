"""R7440. Rebuild paired votes and simultaneous tests from raw observations."""

import numpy as np
import rtm_repair_apimemo_data as src
from rtm_repair_apimemo_check import physical
from rtm_repair_apimemo_relation import compare

io, PINS = src.io, src.PINS
DEST = src.file(7440, "verify")
_CONTROLS = (0, 1, 2, 3, 15)
_BARS = (0.05, 0.01, 0.01, 0.01, 0.01)


def _tail(d):
    """Count sign assignments at least as favorable as the observed total."""

    def signed(values):
        totals = np.zeros(1, dtype=np.int64)
        for step in values:
            totals = np.concatenate((totals + step, totals - step))
        return totals

    left = signed(d[:16])
    right = np.sort(signed(d[16:]))
    cut = np.searchsorted(right, d.sum() - left, side="left")
    return (len(right) - cut).sum()


def _holm(count):
    """Use the first rank of each distinct tail count, including exact ties."""
    adj = np.empty(count.shape, dtype=float)
    for index, value in np.ndenumerate(count):
        upper = max(int(t) * int((count >= t).sum()) for t in count.flat if t <= value)
        adj[index] = min(upper / 2**32, 1.0)
    return adj


def _direct(runs):
    result = np.empty((32, 2, 4))
    for i, (past, probe, query) in enumerate(runs):
        for world in (0, 1):
            result[i, world, :3] = compare(
                past[0], past[world + 1], probe[0], probe[world + 1], *query
            )
        # Swapping only the older record keeps the second score unchanged.
        result[i, :, 3] = (result[i, ::-1, 0] + result[i, :, 1]) / 2
    return result


def decisions(d, raw):
    """Reconstruct both displays in canonical order and check all write paths."""
    if len(raw) != 2 or np.shape(d["runs"]) != (32, 3, 3):
        raise ValueError("Expected two captures and 32 pairs of three executions")
    np.testing.assert_array_equal(d["rows"], list(np.ndindex(32, 2, 2)))
    checks = np.stack([physical(r) for r in raw])
    margin = np.empty((2, 32, 2, 2, 17))
    for model, r in enumerate(raw):
        x = r["logits"].astype(float).reshape(25, 32, 2, 2, 2)
        ab = x[..., 0] - x[..., 1]
        paired = ab[..., 0] - ab[..., 1]
        margin[model, ..., 0] = paired[0, :, :, None]
        for method in range(1, 13):
            start = 2 * method - 1
            margin[model, ..., method] = np.moveaxis(paired[start : start + 2], 0, -1)
    margin[..., 13:] = _direct(d["runs"])[None, :, None, :, :]
    votes = np.where(abs(margin) <= 1e-12, 0, np.sign(margin)).astype(np.int8)
    return {
        "votes": votes,
        "margin": margin,
        "checks": checks,
        "passed": (checks <= 1e-5).all(1),
        "threshold": np.asarray(_BARS),
        "control": np.asarray(_CONTROLS),
    }


def rebuild(z):
    """Count half-points within an operation pair before reversing its sign."""
    votes = z["votes"]
    target = np.array([1, -1])[:, None]
    credit = np.where(votes == 0, 1, 2 * (votes == target))
    score = credit.sum((2, 3))
    lang = credit.sum((1, 3)) / 128
    domains = np.stack([part.sum(1) / 128 for part in np.split(score, 2, axis=1)], 1)
    diff = np.stack([score[..., 4] - score[..., k] for k in _CONTROLS], axis=2)
    omitted = np.stack(
        [np.delete(diff, j, axis=1).mean(1) / 8 for j in range(32)], axis=1
    )
    exceed = np.array(
        [[_tail(col) for col in model.T] for model in diff], dtype=np.int64
    )
    adjusted = _holm(exceed)
    valid = (
        (adjusted <= 0.05)
        & (diff.mean(1) / 8 >= np.asarray(_BARS) - 1e-12)
        & (omitted.min(1) > 0)
        & z["passed"][:, None]
    )
    valid[:, 0] &= (lang[..., 4] > lang[..., 0]).all(1)
    return {
        "score": score,
        "lang": lang,
        "domains": domains,
        "diff": diff,
        "omitted": omitted,
        "exceed": exceed,
        "adjusted": adjusted,
        "valid": valid,
    }


def _check(saved, fresh):
    if saved.keys() != fresh.keys():
        raise ValueError("Changed result fields")
    for key, x in fresh.items():
        y = np.asarray(saved[key])
        if y.shape != x.shape or y.dtype.kind != x.dtype.kind:
            raise ValueError(f"Unexpected {key} dimensions or type")
        if x.dtype.kind == "f":
            if not np.isfinite(y).all() or not np.isfinite(x).all():
                raise ValueError(f"Nonfinite {key}")
            np.testing.assert_allclose(x, y, atol=1e-12, rtol=0, err_msg=key)
        else:
            np.testing.assert_array_equal(x, y, err_msg=key)


def report():
    import rtm_repair_apimemo_policy as p
    import rtm_repair_apimemo_score as s

    z = decisions(*p.inputs())
    _check(io.load(p.DEST, PINS[7438]), z)
    y = rebuild(z)
    _check(io.load(s.DEST, PINS[7439]), y)
    return {
        "run": 7440,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7435, 7436, 7437, 7438, 7439)],
        "layout": "Replay token and write controls, paired votes and the relation baseline. Enumerate sign changes in two sets of sixteen and verify all ten comparisons jointly.",
    }, {"checks": z["checks"], "adjusted": y["adjusted"], "valid": y["valid"]}


if __name__ == "__main__":
    io.save(DEST, *report())
