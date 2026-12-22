"""R7627. Test interaction beyond the same decoder with independent logit changes."""

import numpy as np
import rtm_repair_memojoin_policy as p
from rtm_repair_memobind_score import holm

io, PINS, src = p.io, p.PINS, p.src
LOCK = "6a569d12103b37b1efbaae57c16ec6efc5bc81865d595c2059a3bcea714c94e6"
COMMIT = "bc1f93340e43d2b21acfc97a87c4f966b98dc059"
DEST = src.file(7627, "score")


def signs():
    _i, _, a, b, _ = src.ROWS[::2].T
    return (1 - 2 * (a ^ b)[:, None]) * (1 - 2 * (src.WORLDS[:, 0] ^ src.WORLDS[:, 1]))


def evaluate(z):
    vote = z["vote"]
    if vote.shape != (2, 32, 8, 4, 14) or not np.isin(vote, (-1, 0, 1)).all():
        raise ValueError("Expected signed votes")
    target = signs().reshape(1, 32, 8, 4, 1)
    points = (1 + target * vote).reshape(2, 8, 4, 2, 4, 4, 14)
    groups = points.mean((2, 3, 4, 5)) / 2
    language = points.mean((1, 2, 4, 5)) / 2
    overall = groups.mean(1)
    if not (groups[..., 9:12] == 0.5).all() or not (language[..., 9:12] == 0.5).all():
        raise ValueError("Leaked world label")
    diff = groups[..., :1] - groups[..., 1:8]
    flip = 1 - 2 * ((np.arange(256)[:, None] >> np.arange(8)) & 1)
    raw = (np.abs(flip @ diff) >= abs(diff.sum(1))[:, None]).mean(1)
    adj = holm(raw)
    gain = diff.mean(1)
    by_lang = language[..., :1] - language[..., 1:8]
    preserve = overall[:, 12] >= overall[:, 11]
    ok = (
        (raw <= 0.05)
        & (by_lang > 0).all(1)
        & (gain >= np.array([0.02] * 5 + [0.005] * 2))
        & ((overall[:, 0] >= 0.6) & preserve)[:, None]
    )
    # Matched signed factorial effect on the original paired margins.
    effects = (target * z["margins"]).mean(3)
    np.testing.assert_allclose(effects[..., 1], 0, rtol=0, atol=1.0e-10)
    np.testing.assert_allclose(effects[..., 0], effects[..., 8], rtol=0, atol=1.0e-10)
    return {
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
    if LOCK != PINS[7626]:
        raise ValueError("Changed choices")
    return {
        "run": 7627,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Four worlds for every context. Exact two-sided paired sign flips on eight families. Raw intersection-union maximum and individual Holm corrections. Effects are the signed four-world interaction contrasts.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
