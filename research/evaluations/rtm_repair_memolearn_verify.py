"""R7452. Rebuild paired choices, the fixed relation control and all ten tests."""

import numpy as np
import rtm_repair_memolearn_data as src
from rtm_repair_apimemo_relation import compare
from rtm_repair_apimemo_verify import _check, _holm, _tail

io, PINS = src.io, src.PINS
DEST = src.file(7452, "verify")
_LIMITS = (0.003, 0, 1e-5, 0, 1e-5, 0, 0.003)
_BARS = (0.05, 0.01, 0.01, 0.01, 0.01)


def _fixed(runs):
    """Replay the cosine control directly from argument and result literals."""
    logits = np.empty((2, 128, 2))
    for i, (past, probe, request) in enumerate(runs):
        for world in range(2):
            gap = compare(
                past[0], past[world + 1], probe[0], probe[world + 1], *request
            )[2]
            pair = np.array([gap, -gap]) / 2
            logits[world, 4 * i : 4 * i + 4] = [pair, pair[::-1], pair, pair[::-1]]
    return logits


def decisions(d, raw):
    """Compare both displays in the canonical order, keeping worlds separate."""
    from rtm_repair_memolearn_policy import physical

    if len(raw) != 2 or np.shape(d["runs"]) != (32, 3, 3):
        raise ValueError("Expected two captures and 32 three-call episodes")
    np.testing.assert_array_equal(d["rows"], list(np.ndindex(32, 2, 2)))
    fixed = _fixed(d["runs"])
    margin = np.empty((2, 32, 2, 2, 13))
    checks = []
    for model, r in enumerate(raw):
        x = np.asarray(r["logits"], dtype=float)
        if x.shape != (13, 2, 128, 2) or not np.isfinite(x).all():
            raise ValueError("Invalid held-out logits")
        np.testing.assert_array_equal(x[0, 0], x[0, 1], err_msg="Neutral world leak")
        np.testing.assert_allclose(
            x[2], fixed, rtol=0, atol=1e-12, err_msg="Fixed relation"
        )
        for item, language in np.ndindex(32, 2):
            row = 4 * item + 2 * language
            ab = x[:, :, row, 0] - x[:, :, row, 1]
            ba = x[:, :, row + 1, 0] - x[:, :, row + 1, 1]
            margin[model, item, language] = (ab - ba).T
        checks.append(physical(r))
    checks = np.asarray(checks, dtype=float)
    if checks.shape != (2, 7) or not np.isfinite(checks).all() or (checks < 0).any():
        raise ValueError("Invalid physical checks")
    votes = np.zeros(margin.shape, dtype=np.int8)
    votes[margin > 1e-12] = 1
    votes[margin < -1e-12] = -1
    # A per-logit rounding tolerance must not hide a changed paired decision.
    canonical = 4 * fixed[:, ::2, 0].T.reshape(32, 2, 2)
    expected = np.where(abs(canonical) <= 1e-12, 0, np.sign(canonical))
    for model in range(2):
        np.testing.assert_array_equal(votes[model, ..., 2], expected)
    return {
        "margin": margin,
        "votes": votes,
        "checks": checks,
        "passed": np.all(checks <= _LIMITS, axis=1),
        "control": np.arange(5),
        "threshold": np.asarray(_BARS),
    }


def rebuild(z):
    """Each language contributes two decisions to the operation-pair score."""
    votes = z["votes"]
    if votes.shape != (2, 32, 2, 2, 13) or not np.isin(votes, [-1, 0, 1]).all():
        raise ValueError("Invalid paired decisions")
    credit = np.where(votes == 0, 1, 2 * (votes == np.array([1, -1])[:, None]))
    score = credit.sum((2, 3))
    lang = credit.sum((1, 3)) / 128
    domains = np.stack((score[:, :16].sum(1), score[:, 16:].sum(1)), axis=1) / 128
    diff = np.stack([score[..., 5] - score[..., c] for c in range(5)], axis=2)
    omitted = np.stack(
        [np.delete(diff, i, axis=1).sum(1) for i in range(32)], axis=1
    ) / (31 * 8)
    exceed = np.array([[_tail(d) for d in model.T] for model in diff], dtype=np.int64)
    adjusted = _holm(exceed)
    valid = np.empty((2, 5), dtype=bool)
    for model, c in np.ndindex(valid.shape):
        valid[model, c] = (
            z["passed"][model]
            and diff[model, :, c].sum() >= 256 * _BARS[c]
            and np.all(lang[model, :, 5] > lang[model, :, c])
            and np.all(omitted[model, :, c] > 0)
            and adjusted[model, c] <= 0.05
        )

    family = [(i,) for i in range(32) if i not in {8, 9, 11, 16, 19, 20}] + [
        (8, 16),
        (9, 20),
        (11, 19),
    ]
    grouped = np.stack([diff[:, list(g)].sum(1) for g in family], axis=1)
    count = np.array([[_tail(d) for d in model.T] for model in grouped])
    cluster_p = _holm(count * 8)
    left = np.stack([np.delete(diff, g, axis=1).mean(1) / 8 for g in family], axis=1)
    return {
        "clusterHolm": cluster_p,
        "clusterOmitMin": left.min(1),
        "score": score,
        "lang": lang,
        "domains": domains,
        "diff": diff,
        "omitted": omitted,
        "exceed": exceed,
        "adjusted": adjusted,
        "valid": valid,
    }


def report():
    import rtm_repair_memolearn_policy as p
    import rtm_repair_memolearn_score as s

    z = decisions(*p.inputs())
    _check(io.load(p.DEST, PINS[7450]), z)
    y = rebuild(z)
    _check(io.load(s.DEST, PINS[7451]), y)
    return {
        "run": 7452,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7447, 7448, 7449, 7450, 7451)],
        "layout": "Recompute fixed cosine logits from literals and verify paired choices. Recheck ten comparisons with language, omitted-pair, physical and joint Holm gates.",
    }, {"checks": z["checks"], "adjusted": y["adjusted"], "valid": y["valid"]}


if __name__ == "__main__":
    io.save(DEST, *report())
