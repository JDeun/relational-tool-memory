"""R7675. Test display consistency at the original inference budget."""

import numpy as np
import rtm_repair_memosymmetry_policy as p
from rtm_repair_memobind_score import holm

io, PINS, src = p.io, p.PINS, p.src
LOCK = "704e7bce7a3f9b60f43c59fa63d04f04d84d92ecf96805aa1c205ea463cb115c"
COMMIT = "043006f1f95e054e420e1bacf5dd96e19528f9a2"
DEST = src.file(7675, "score")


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


def one_display(vote):
    if vote.shape != (2, 3, 4, 1024) or not np.isin(vote, (-1, 0, 1)).all():
        raise ValueError("Missing individual answers")
    orient = 1 - 2 * src.ROWS[:, 4]
    target = signs().T.repeat(2, axis=1) * orient
    return (1 + vote * target).mean((2, 3)) / 2


def evaluate(z):
    vote = z["vote"]
    if vote.shape != (2, 64, 8, 4, 20) or not np.isin(vote, (-1, 0, 1)).all():
        raise ValueError("Expected signed votes")
    target = signs().reshape(1, 64, 8, 4, 1)
    points = (1 + target * vote).reshape(2, 16, 4, 2, 4, 4, 20)
    groups = points.mean((2, 3, 4, 5)) / 2
    language = points.mean((1, 2, 4, 5)) / 2
    overall = groups.mean(1)
    if not (groups[..., 11:14] == 0.5).all() or not (language[..., 11:14] == 0.5).all():
        raise ValueError("Leaked world label")
    domain = groups.reshape(2, 2, 8, 20).mean(2)
    inconsistent = (np.ptp(points, axis=4) > 0).mean((1, 2, 3, 4))
    single = one_display(z["singleVote"])
    comparisons = [1, 18, 2, 3, 4, 5, 6, 7, 17, 8, 9]
    diff = groups[..., :1] - groups[..., comparisons]
    retain = (
        (overall[:, 0:1] - overall[:, [1, 18]] >= 0.01).all(1)
        & (inconsistent[:, 0:1] <= 0.75 * inconsistent[:, [1, 18]]).all(1)
        & (domain[:, :, :1] - domain[:, :, [1, 18]] >= -0.01).all((1, 2))
        & (overall[:, 14:15] - overall[:, [15, 19]] >= -0.005).all(1)
        & (single[:, :1] - single[:, 1:] >= -0.005).all(1)
    )
    flip = 1 - 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1)
    raw = (np.abs(flip @ diff) >= abs(diff.sum(1))[:, None]).mean(1)
    adj = holm(raw)
    gain = diff.mean(1)
    by_lang = language[..., :1] - language[..., comparisons]
    preserve = overall[:, 14] >= overall[:, 13]
    ok = (
        (raw <= 0.05)
        & (by_lang > 0).all(1)
        & (gain >= np.array([0.01] * 2 + [0.02] * 7 + [0.005] * 2))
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
        "single": single,
        "inconsistent": inconsistent,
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
    if LOCK != PINS[7674]:
        raise ValueError("Changed choices")
    return {
        "run": 7675,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Four worlds for every context. Exact two-sided paired sign flips on sixteen families. Raw intersection-union maximum and individual Holm corrections. Effects are the signed four-world interaction contrasts.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
