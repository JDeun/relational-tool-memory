"""R7708. Evaluate symmetric finite differences without combining prompt displays."""

import numpy as np
import rtm_repair_memopolar_policy as p
from rtm_repair_memobind_score import holm
from rtm_repair_memodisplay_score import target

io, PINS, src = p.io, p.PINS, p.src
LOCK = "c210d777423f3ba3145c52183b7ff0f27539b94b081efc71f5c5f111dbe17f95"
COMMIT = "ca6e5c3bb57f62666f759331107d57523feb7913"
DEST = src.file(7708, "score")
OPP = np.array([1, 8, 9, 10, 11, 12, 13, 14, 15, 2, 3, 4])
LOW = np.array([0.01] + [0.02] * 6 + [0.005] * 2 + [0.02] * 3)


def evaluate(z, raw):
    v = z["vote"]
    if v.shape != (2, 4, 1024, 20) or not np.isin(v, (-1, 0, 1)).all():
        raise ValueError("Bad vote table")
    points = ((1 + v * target()[None, :, :, None]) / 2).reshape(2, 4, 16, 4, 2, 8, 20)
    groups = points.mean((1, 3, 4, 5))
    overall = groups.mean(1)
    language = points.mean((1, 2, 3, 5))
    domain = groups.reshape(2, 2, 8, 20).mean(2)
    np.testing.assert_array_equal(groups[..., 5:8], 0.5)
    np.testing.assert_array_equal(language[..., 5:8], 0.5)
    disagree = (v[:, :, ::2] != -v[:, :, 1::2]).mean((1, 2))
    diff = groups[..., :1] - groups[..., OPP]
    signs = 1 - 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1)
    probs = (np.abs(signs @ diff) >= abs(diff.sum(1))[:, None]).mean(1)
    gain = diff.mean(1)
    lg = language[..., :1] - language[..., OPP]
    retain = (
        (overall[:, 0] >= 0.55)
        & (disagree[:, 0] <= 0.05)
        & (gain[:, 0] >= 0.01)
        & (lg[..., 0] > 0).all(1)
        & (domain[..., 0] - domain[..., 1] >= -0.01).all(1)
    )
    superior = (
        retain
        & (overall[:, 0] >= 0.60)
        & (gain >= LOW).all(1)
        & (lg > 0).all((1, 2))
        & (probs <= 0.05).all(1)
    )
    changed = np.stack([r["injectedTop"] != r["ordinaryFirst"][None] for r in raw])
    kl = np.stack([r["injectedKL"] for r in raw])
    if changed.shape != (2, 3, 24) or kl.shape != changed.shape:
        raise ValueError("Missing ordinary prompts")
    preserved = (changed.mean(2) <= 0.05) & (kl.mean(2) <= 0.02)
    ms = np.quantile(np.stack([r["timing"] for r in raw]), [0.25, 0.5, 0.75], axis=1)
    return {
        "overall": overall,
        "groups": groups,
        "domain": domain,
        "language": language,
        "disagree": disagree,
        "gain": gain,
        "languageGain": lg,
        "comparisons": OPP,
        "p": probs,
        "adjusted": holm(probs),
        "retain": retain,
        "superior": superior,
        "changed": changed,
        "kl": kl,
        "preserved": preserved,
        "timing": ms,
    }


def report():
    if LOCK != PINS[7707]:
        raise ValueError("Altered decision file")
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7705)]
    return {
        "run": 7708,
        "registration": src.REG,
        "sources": [PINS[7705], PINS[7706], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Prespecified signed-write comparisons. Exact family sign-flip probabilities, Holm across 24. Off-task KL is measured after adding the full-vocabulary contrast to the unedited logits, versus a raw joint edit. Timing quartiles in milliseconds on cached inputs.",
    }, evaluate(io.load(p.DEST, LOCK), raw)


if __name__ == "__main__":
    io.save(DEST, *report())
