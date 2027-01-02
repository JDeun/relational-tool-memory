"""R7723. Compare selective and relation-only changes without combining prompt displays."""

import numpy as np
import rtm_repair_memoselective_policy as p
from rtm_repair_memobind_score import holm
from rtm_repair_memodisplay_score import target

io, PINS, src = p.io, p.PINS, p.src
LOCK = "821ae1c230b742fdfe5354c6aac9238f2a54e610569efd2b4dfce696e7b2d6c2"
COMMIT = "6009bad7df93057e7b2f3fb7bbea74179ee8d522"
DEST = src.file(7723, "score")
OPP = np.array([15, 14, 2, 8, 17, 10, 11, 12, 13, 18, 19, 20, 21, 22, 23])
LOW = np.array([0.01] + [0.02] * 14)


def evaluate(z, raw):
    v = z["vote"]
    if v.shape != (2, 4, 1024, 24) or not np.isin(v, (-1, 0, 1)).all():
        raise ValueError("Bad vote table")
    points = ((1 + v * target()[None, :, :, None]) / 2).reshape(2, 4, 16, 4, 2, 8, 24)
    groups = points.mean((1, 3, 4, 5))
    overall = groups.mean(1)
    language = points.mean((1, 2, 3, 5))
    domain = groups.reshape(2, 2, 8, 24).mean(2)
    np.testing.assert_array_equal(groups[..., 5:8], 0.5)
    np.testing.assert_array_equal(language[..., 5:8], 0.5)
    disagree = (v[:, :, ::2] != -v[:, :, 1::2]).mean((1, 2))
    diff = groups[..., :1] - groups[..., OPP]
    signs = 1 - 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1)
    probs = (np.abs(signs @ diff) >= abs(diff.sum(1))[:, None]).mean(1)
    gain = diff.mean(1)
    lg = language[..., :1] - language[..., OPP]
    retain = (
        (overall[:, 0] >= 0.60)
        & (disagree[:, 0] <= 0.05)
        & (gain[:, 0] >= 0.01)
        & (lg[..., 0] > 0).all(1)
        & (domain[..., 0] - domain[..., 15] >= -0.01).all(1)
    )
    superior = (
        retain
        & (overall[:, 0] >= 0.60)
        & (gain >= LOW).all(1)
        & (lg > 0).all((1, 2))
        & (holm(probs) <= 0.05).all(1)
    )
    selected = (overall[:, 16] - overall[:, 0] >= 0.01) & (
        language[..., 16] > language[..., 0]
    ).all(1)
    agreement = (v[0] == v[1]).mean((0, 1))
    best = overall[:, OPP[5:]].max(-1)
    changed = np.stack([r["injectedTop"] != r["ordinaryFirst"][None] for r in raw])
    kl = np.stack([r["injectedKL"] for r in raw])
    if changed.shape != (2, 3, 24) or kl.shape != changed.shape:
        raise ValueError("Missing ordinary prompts")
    preserved = (changed.mean(2) <= 0.05) & (kl.mean(2) <= 0.02)
    ms = np.quantile(np.stack([r["timing"] for r in raw]), [0.25, 0.5, 0.75], axis=1)
    return {
        "agreement": agreement,
        "selected": selected,
        "best": best,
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
    if LOCK != PINS[7722]:
        raise ValueError("Altered decision file")
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7720)]
    return {
        "run": 7723,
        "registration": src.REG,
        "sources": [PINS[7720], PINS[7721], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Prespecified signed-write comparisons. Exact family sign-flip probabilities, Holm across 30. Off-task KL is measured after adding the full-vocabulary contrast to the unedited logits, versus a raw joint edit. Timing quartiles in milliseconds on cached inputs.",
    }, evaluate(io.load(p.DEST, LOCK), raw)


if __name__ == "__main__":
    io.save(DEST, *report())
