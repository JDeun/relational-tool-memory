"""R7690. Prespecified per-family comparisons and off-task interference."""

import numpy as np
import rtm_repair_memofactor_policy as p
from rtm_repair_memobind_score import holm
from rtm_repair_memodisplay_score import target

io, PINS, src = p.io, p.PINS, p.src
LOCK = "cd77b1765c06c4c6ebf5314eb0a30153016f85eebe7cdba919704d76b028e1be"
COMMIT = "0dd7a058085cbc432fde2de034c5b821ceae81c5"
DEST = src.file(7690, "score")
BASE = [0, 13]
OPP = np.array([[1, 2, 3, 7, 8, 9, 10, 11], [14, 15, 16, 17, 18, 9, 10, 19]])


def objectives(g, o, lang, domain, disagree):
    n = 16
    idx = np.array(BASE)
    pair = g[..., idx, None] - g[..., OPP]
    diff = np.concatenate([pair.reshape(2, n, 16), g[..., 13:14] - g[..., 0:1]], -1)
    weights = 1 - 2 * ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1)
    raw = (np.abs(weights @ diff) >= abs(diff.sum(1))[:, None]).mean(1)
    adjusted = holm(raw)
    gain = pair.mean(1)
    lg = lang[..., idx, None] - lang[..., OPP]
    retain = (
        (o[:, idx] >= 0.55)
        & (disagree[:, idx] <= 0.1)
        & (gain[..., :3] >= np.array([0.03, 0.02, 0.02])).all(2)
        & (lg[..., 1:3] > 0).all((1, 3))
    )
    retain[:, 1] &= (o[:, 13] - o[:, 0] >= 0.01) & (
        domain[..., 13] - domain[..., 0] >= -0.01
    ).all(1)
    largest = raw[:, :16].reshape(2, 2, 8).max(2)
    largest[:, 1] = np.maximum(largest[:, 1], raw[:, 16])
    superior = (
        retain
        & (o[:, idx] >= 0.60)
        & (gain[..., 3:] >= 0.02).all(2)
        & (lg > 0).all((1, 3))
        & (largest <= 0.05)
    )
    superior[:, 1] &= (lang[..., 13] > lang[..., 0]).all(1)
    return {
        "gain": gain,
        "languageGain": lg,
        "refitDiff": diff[..., 16],
        "p": raw,
        "adjusted": adjusted,
        "largest": largest,
        "retain": retain,
        "superior": superior,
        "comparisons": OPP,
    }


def evaluate(z, raw):
    v = z["vote"]
    if v.shape != (2, 4, 1024, 20) or not np.isin(v, (-1, 0, 1)).all():
        raise ValueError("Invalid choice")
    points = ((1 + v * target()[None, :, :, None]) / 2).reshape(2, 4, 16, 4, 2, 8, 20)
    groups = points.mean((1, 3, 4, 5))
    language = points.mean((1, 2, 3, 5))
    domain = groups.reshape(2, 2, 8, 20).mean(2)
    overall = groups.mean(1)
    np.testing.assert_array_equal(groups[..., 4:7], 0.5)
    np.testing.assert_array_equal(language[..., 4:7], 0.5)
    disagree = (v[:, :, ::2] != -v[:, :, 1::2]).mean((1, 2))
    changed = np.stack([r["injectedTop"] != r["ordinaryFirst"][None] for r in raw])
    kl = np.stack([r["injectedKL"] for r in raw])
    if changed.shape != (2, 2, 24) or kl.shape != changed.shape:
        raise ValueError("Missing ordinary questions")
    preserved = (changed.mean(2) <= 0.05) & (kl.mean(2) <= 0.02)
    return dict(
        overall=overall,
        groups=groups,
        domain=domain,
        language=language,
        disagree=disagree,
        changed=changed,
        kl=kl,
        preserved=preserved,
        **objectives(groups, overall, language, domain, disagree),
    )


def report():
    if PINS[7689] != LOCK:
        raise ValueError("Changed choices")
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7687)]
    return {
        "run": 7690,
        "registration": src.REG,
        "sources": [PINS[7687], PINS[7688], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Readouts follow R7689. Per backbone, eight comparisons each for frozen and refit followed by refit against frozen. Two-sided exact family sign flips, Holm across 34. Off-task gate tests unrelated joint writes.",
    }, evaluate(io.load(p.DEST, LOCK), raw)


if __name__ == "__main__":
    io.save(DEST, *report())
