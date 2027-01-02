"""R8882. Transferred ridge readers, source reliability and matched controls."""

import numpy as np
import rtm_repair_memodaybulletin_data as bulletin
import rtm_repair_memodayridgegate_data as data
from rtm_repair_memodayonestate_score import _codes

SEED = 888001


def _reliability(w, group, right):
    """Use one source outcome per policy, independent of its four requests."""
    if (
        w.shape != (64,)
        or w.dtype.kind != "f"
        or not np.isfinite(w).all()
        or ((w < 0) | (w > 1)).any()
    ):
        raise ValueError("Expected one selected-source probability per policy")
    n = group.sum(1)
    hits = (group & right).sum(1)
    probabilities = np.column_stack((w, np.ones(64), np.full(64, 0.5)))
    errors = (probabilities - right[:, None]) ** 2
    return {
        "groupN": n,
        "correctSources": hits,
        "sourceRate": np.divide(hits, n, out=np.full(3, -1.0), where=n > 0),
        "meanWeight": np.divide(group @ w, n, out=np.full(3, -1.0), where=n > 0),
        "brier": errors.mean(0),
        "brierByGroup": np.divide(
            group @ errors, n[:, None], out=np.full((3, 3), -1.0), where=n[:, None] > 0
        ),
    }


def _effects(correct, fixed):
    """Apply identical draws of paired languages to all nine accuracy contrasts."""
    counts = correct.sum(-1)
    single, weighted = counts[:, :, 0], counts[:, :, 2]
    controls = [0, 1, 3]
    diffs = np.concatenate(
        [
            single[..., 2:3] - fixed[:, :, 2:3].sum(-1),
            weighted[..., 2:3] - counts[:, :, [1, 3], 2],
            single[..., 2:3] - single[..., controls],
            weighted[..., 2:3] - weighted[..., controls],
        ],
        axis=2,
    )
    families = diffs.reshape(2, 32, 2, 9).sum(2)
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 32))
    sampled = families[:, draws].sum(2) / 256
    ci = np.moveaxis(np.quantile(sampled, (0.025, 0.975), axis=1), 0, -1)
    gains = families.sum(1)
    lower_positive = ci[..., 0] > 0
    return {
        "delta": gains / 256,
        "ci": ci,
        "passed": (gains[:, 0] >= 8)
        & (100 * single[..., 2].sum(1) >= 55 * 256)
        & lower_positive[:, 0],
        "trustPass": ((gains[:, 1:3] >= 4) & lower_positive[:, 1:3]).all(1),
        "unique": ((gains[:, 3:] >= 6) & lower_positive[:, 3:]).reshape(2, 2, 3).all(2),
    }


def summarize(lock, choice, baseline, truth):
    choice = _codes(choice, (64,), 2)
    source = _codes(truth["source"], (64,), 2)
    reports = _codes(truth["truth"], (64, 4, 2), 2)
    target = _codes(truth["target"], (64, 4), 2)
    p = np.arange(64)
    np.testing.assert_array_equal(target, reports[p, :, source])
    combinations = 2 * reports[..., 0] + reports[..., 1]
    if not (np.sort(combinations, axis=1) == np.arange(4)).all():
        raise ValueError("Expected four different report pairs per policy")
    pred = _codes(lock["pred"], (2, 64, 4, 4, 4), 2)
    base = _codes(baseline, (2, 64, 8, 2, 4), 2)[:, :, :4]
    fixed = np.where(choice[None, :, None, None], base[..., 1, :], base[..., 0, :])
    fixed_right = fixed == target[None, :, None]
    correct = pred == target[None, :, None, None]
    follows = pred == reports[p, :, choice][None, :, None, None]
    groups = _codes(lock["group"], (64,), 3) == np.arange(3)[:, None]
    same = (reports[..., 0] == reports[..., 1])[None, :, None, None]
    english = (p % 2 == 0)[None, :, None, None, None]

    def split(mask):
        return np.stack([(correct & m).sum((1, 4)) for m in (mask, ~mask)], axis=-1)

    return {
        "hits": correct.sum((1, 4)),
        "fixedHits": fixed_right.sum((1, 3)),
        "fidelity": follows.sum((1, 4)),
        "yes": pred.sum((1, 4)),
        "byAgreement": split(same),
        "byLanguage": split(english),
        "byGroup": np.stack([correct[:, g].sum((1, 4)) for g in groups], axis=-1),
        **_reliability(lock["w"], groups, choice == source),
        **_effects(correct, fixed_right),
    }


def report():
    choice = bulletin.read(8874)["choice"]
    baseline = bulletin.read(8877)["pred"]
    return {
        "run": 8882,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8874, 8877, 8881)],
        "seed": SEED,
        "layout": (
            "Model, variant (single, dual selected, dual weighted, dual half), method "
            "(direct, off, internal, explicit). Hits use true source, fidelity uses "
            "selected source. Agreement same/different, language English/Korean. "
            "Groups checked, unchecked uncertain, unchecked stable. Brier columns "
            "learned probability, 1 and 0.5. Empty group rates and scores are -1. "
            "Internal differences compare single to fixed, weighted to dual selected "
            "and half, then single and weighted to their respective direct, off and "
            "explicit controls. Unique tests single then weighted. Saved logits only."
        ),
    }, summarize(data.read(8881), choice, baseline, bulletin.labels())


if __name__ == "__main__":
    data.io.save(data.file(8882, "score"), *report())
