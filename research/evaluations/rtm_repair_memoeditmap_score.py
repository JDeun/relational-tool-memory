"""R7775. Measure the gain from signed edit evidence without combining prompt displays."""

import numpy as np
import rtm_repair_memoeditmap_policy as p
from rtm_repair_memobind_score import holm
from rtm_repair_memodisplay_score import target

io, PINS, src = p.io, p.PINS, p.src
LOCK = "394d49f15a659b01293a0601b891726bf6a7bda58e9d2cbcfa3b6ce17c89c7aa"
COMMIT = "08486900c5c9c51ff89523a83acdb974f99bb565"
DEST = src.file(7775, "score")
OPP = np.array(
    [15, 14, 2, 8, 17, 10, 11, 12, 13, 18, 19, 20, 21, 22, 23, 24, 25, 26, 36]
)
LOW = np.array([0.01] + [0.02] * 14 + [0.01] * 3 + [0.02])


def evaluate(z, raw):
    v = z["vote"]
    if v.shape != (2, 4, 1024, 37) or not np.isin(v, (-1, 0, 1)).all():
        raise ValueError("Bad vote table")
    points = ((1 + v * target()[None, :, :, None]) / 2).reshape(2, 4, 16, 4, 2, 8, 37)
    groups = points.mean((1, 3, 4, 5))
    overall = groups.mean(1)
    language = points.mean((1, 2, 3, 5))
    domain = groups.reshape(2, 2, 8, 37).mean(2)
    np.testing.assert_array_equal(groups[..., 5:8], 0.5)
    np.testing.assert_array_equal(language[..., 5:8], 0.5)
    disagree = (v[:, :, ::2] != -v[:, :, 1::2]).mean((1, 2))
    diff = groups[..., :1] - groups[..., OPP]
    signs = 1 - 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1)
    probs = (np.abs(signs @ diff) >= abs(diff.sum(1))[:, None]).mean(1)
    gain = diff.mean(1)
    lg = language[..., :1] - language[..., OPP]
    adjusted = holm(probs)
    baselineAdjusted = holm(probs[:, 15])
    retain = (
        (overall[:, 0] >= 0.60)
        & (disagree[:, 0] <= 0.05)
        & (gain[:, 15] >= 0.02)
        & (lg[..., 15] > 0).all(1)
        & ((domain[..., 0] - domain[..., 24]) >= -0.01).all(1)
        & (baselineAdjusted <= 0.05)
    )
    superior = (
        retain
        & (gain >= LOW).all(1)
        & (lg > 0).all((1, 2))
        & (adjusted <= 0.05).all(1)
        & (domain[..., 0] - domain[..., 15] >= -0.01).all(1)
    )
    agreement = (v[0] == v[1]).mean((0, 1))
    best = overall[:, np.r_[OPP[5:15], 36]].max(-1)
    match = (v[..., :1] == v).mean((1, 2))
    mimic = (match[:, 18] >= 0.99) & (abs(overall[:, 0] - overall[:, 18]) <= 0.01)
    m = z["margins"]
    if m.shape != v.shape or not np.isfinite(m).all():
        raise ValueError("Missing margins")
    mae = abs(m[..., :1] - m).mean((1, 2))
    var = m[..., 0].var((1, 2))
    loss = ((m[..., 0] - m[..., 18]) ** 2).mean((1, 2))
    r2 = 1 - np.divide(loss, var, out=np.ones_like(var), where=var > 0)
    changes = (v[..., :1] != v[..., 24:27]).sum((1, 2))
    changed = np.stack([r["injectedTop"] != r["ordinaryFirst"][None] for r in raw])
    kl = np.stack([r["injectedKL"] for r in raw])
    if changed.shape != (2, 3, 24) or kl.shape != changed.shape:
        raise ValueError("Missing ordinary prompts")
    preserved = (changed.mean(2) <= 0.05) & (kl.mean(2) <= 0.02)
    ms = np.quantile(np.stack([r["timing"] for r in raw]), [0.25, 0.5, 0.75], axis=1)
    return {
        "agreement": agreement,
        "baselineAdjusted": baselineAdjusted,
        "match": match,
        "mimic": mimic,
        "mae": mae,
        "changes": changes,
        "r2": r2,
        "variance": var,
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
        "adjusted": adjusted,
        "retain": retain,
        "superior": superior,
        "changed": changed,
        "kl": kl,
        "preserved": preserved,
        "timing": ms,
    }


def report():
    if LOCK != PINS[7774]:
        raise ValueError("Altered decision file")
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7772)]
    return {
        "run": 7775,
        "registration": src.REG,
        "sources": [PINS[7772], PINS[7773], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Prespecified signed-write comparisons. Exact family sign-flip probabilities, Holm across 38 and separately across two prior-reader tests. R2 is meaningful only with nonzero variance. Off-task KL is measured after adding the full-vocabulary contrast to the unedited logits, versus a raw joint edit. Timing quartiles in milliseconds on cached inputs.",
    }, evaluate(io.load(p.DEST, LOCK), raw)


if __name__ == "__main__":
    io.save(DEST, *report())
