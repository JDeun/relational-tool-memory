"""R7660. Test numerical writes against a matched mask and direct calculations."""

import numpy as np
import rtm_repair_memonumeric_policy as p
from rtm_repair_memobind_score import holm

io, PINS, src = p.io, p.PINS, p.src
LOCK = "093ea64fed48906e013865b97b00b3a2d8babe222bec9805f28a817db95c31cf"
COMMIT = "69ae7cec687c06d1a5a658c2e469be2d14367000"
DEST = src.file(7660, "score")


def signs():
    _i, _, a, b, _ = src.ROWS[::2].T
    return (1 - 2 * (a ^ b)[:, None]) * (1 - 2 * (src.WORLDS[:, 0] ^ src.WORLDS[:, 1]))


def individual(logits):
    if logits.shape != (2, 4, 2, 1024, 2) or not np.isfinite(logits).all():
        raise ValueError("Incomplete individual predictions")
    label = 1 - (
        src.WORLDS[None, :, None, None, :] ^ src.ROWS[None, None, None, :, 2:4]
    )
    prob = 0.5 + 0.5 * np.tanh(logits.astype(float) / 2)
    score = np.where(abs(logits) <= 1.0e-12, 0.5, (logits > 0) == label)
    return score.mean((1, 3, 4)), ((prob - label) ** 2).mean((1, 3, 4))


def evaluate(z):
    vote = z["vote"]
    if vote.shape != (2, 64, 8, 4, 18) or not np.isin(vote, (-1, 0, 1)).all():
        raise ValueError("Expected signed votes")
    target = signs().reshape(1, 64, 8, 4, 1)
    points = (1 + target * vote).reshape(2, 16, 4, 2, 4, 4, 18)
    groups = points.mean((2, 3, 4, 5)) / 2
    language = points.mean((1, 2, 4, 5)) / 2
    overall = groups.mean(1)
    if not (groups[..., 11:14] == 0.5).all() or not (language[..., 11:14] == 0.5).all():
        raise ValueError("Leaked world label")
    domain = groups.reshape(2, 2, 8, 18).mean(2)
    comparisons = [1, 2, 3, 4, 5, 6, 7, 17, 8, 9]
    diff = groups[..., :1] - groups[..., comparisons]
    numeric = diff[:, 8:, 0]
    contrast = 1 - 2 * ((np.arange(256)[:, None] >> np.arange(8)) & 1)
    numeric_p = (np.abs(contrast @ numeric.T) >= abs(numeric.sum(1))).mean(0)
    retain = (
        (domain[:, 1, 0] >= 0.55)
        & (domain[:, 1, 0] - domain[:, 1, 1] >= 0.03)
        & (domain[:, 0, 0] - domain[:, 0, 1] >= -0.02)
        & (overall[:, 14] >= overall[:, 15])
    )
    flip = 1 - 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1)
    raw = (np.abs(flip @ diff) >= abs(diff.sum(1))[:, None]).mean(1)
    adj = holm(raw)
    gain = diff.mean(1)
    by_lang = language[..., :1] - language[..., comparisons]
    preserve = (overall[:, 14] >= overall[:, 13]) & (overall[:, 14] >= overall[:, 15])
    ok = (
        (raw <= 0.05)
        & (by_lang > 0).all(1)
        & (gain >= np.array([0.01] + [0.02] * 7 + [0.005] * 2))
        & ((overall[:, 0] >= 0.6) & preserve & retain)[:, None]
    )
    # Matched signed factorial effect on the original paired margins.
    effects = (target * z["margins"]).mean(3)
    np.testing.assert_allclose(effects[..., 2], 0, rtol=0, atol=1.0e-10)
    np.testing.assert_allclose(effects[..., 0], effects[..., 10], rtol=0, atol=1.0e-10)
    acc, brier = individual(z["sideLogit"])
    return {
        "domain": domain,
        "retain": retain,
        "numericP": numeric_p,
        "comparisons": np.array(comparisons),
        "sideAccuracy": acc,
        "brier": brier,
        "expected": overall,
        "groups": groups,
        "language": language,
        "gain": gain,
        "p": raw,
        "adjusted": adj,
        "jointP": raw.max(),
        "preserve": preserve,
        "passed": ok,
        "effects": effects,
    }


def report():
    if LOCK != PINS[7659]:
        raise ValueError("Changed choices")
    return {
        "run": 7660,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Four worlds for every context. Exact two-sided paired sign flips on sixteen families. Raw intersection-union maximum and individual Holm corrections. Effects are the signed four-world interaction contrasts.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
