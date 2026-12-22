"""R7905. Recompute numerical controls with one fixed fit and replay all decisions."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofactor_verify import _values
from rtm_repair_memoprecise_verify import _close, _controls
from rtm_repair_memorevise_verify import _paired, _trace, _vote


def _masked(key, coef):
    # Select the untouched columns of each channel independently. This is
    # inference with the full fit, not a second fit on a reduced design.
    keep = np.r_[:19, 33:57]
    weights = coef.reshape(3, 57)[:, keep]
    return np.sum(key[..., keep] * weights, axis=(-1, -2))


def _trace14(r):
    logits = _values(r["logits"], (64, 2, 2, 2, 2, 14, 2))
    # R7863 checks live edits and both repaired ledgers against slot zero.
    checked = _trace({**r, "logits": logits[..., :12, :]})
    return np.concatenate((checked, _paired(logits[..., 12:, :])), axis=-1)


def decisions(d, raw, z):
    if len(raw) != 2:
        raise ValueError("Expected two backbones")
    # R7887 reconstructs train and test features, masses and support from
    # the original observations before refitting the two ridge controls.
    coef, old, controls = _controls(d)
    margins = np.empty((2, 64, 2, 2, 2, 19))
    margins[..., :14] = np.stack([_trace14(r) for r in raw])
    margins[..., 14] = _masked(d["testKey"][..., 0, :, :], coef)
    margins[..., 15:] = controls
    for k, value in (("coef", coef), ("oldCoef", old), ("margins", margins)):
        _close(z[k], value, k)
    votes = _vote(margins)
    _check({"vote": z["vote"]}, {"vote": votes})
    return votes


def _general(raw):
    controls = np.stack([_values(r["control"], (2, 120, 4)) for r in raw])
    disabled, divergence, original, forced = np.moveaxis(controls, -1, 0)
    changed = np.count_nonzero(original != forced, axis=2) / 120
    kl = divergence.mean(2)
    unchanged = (disabled == 0).all(2)
    keep = unchanged & (kl <= 0.02) & (changed <= 0.05)
    return {"kl": kl, "changed": changed, "preserved": keep.all(1)}


def _scores(votes, runs):
    # Truth reversal complements the answer. Clean and earlier-only wrong
    # therefore determine the remaining two cases within each family.
    def endpoint(h):
        diff = votes[:, :, :, h, 0] - votes[:, :, :, 1 - h, 1]
        return 0.5 + diff.reshape(2, 16, 8, 19).mean(2) / 4

    clean, wrong = endpoint(0), endpoint(1)
    a = np.array([0, 5, 2, 5])[:, None] / 20
    b = np.array([0, 2, 5, 5])[:, None] / 20
    groups = (1 - a - b) * clean[:, :, None] + (a - b) * wrong[:, :, None] + b
    changed = runs[:, :2, 1] != runs[:, :2, 2]
    corrections = np.zeros((2, 16, 2, 19, 4))
    for j, t in np.ndindex(2, 2):
        after = 1 + (1 - 2 * t) * votes[:, :, j, t, t]
        for slot in range(2):
            mask = changed[:, j ^ slot]
            old = t ^ (slot == 0)
            new = t ^ (slot == 1)
            before = 1 + (1 - 2 * t) * votes[:, :, j, old, new]
            delta = after - before
            stats = np.stack(
                (before, after, delta.clip(min=0), (-delta).clip(min=0)), axis=-1
            )
            per_tool = stats * mask[None, :, None, None]
            corrections[:, :, slot] += per_tool.reshape(2, 16, 4, 19, 4).sum(2)
    np.testing.assert_array_equal(changed.reshape(16, 8).sum(1), 6)
    corrections /= 24
    return {
        "groups": groups,
        "summary": groups.mean((1, 2)),
        "overall": groups.mean(1),
        "corrections": corrections,
    }


def verify(d, raw, z, y):
    votes = decisions(d, raw, z)
    result = _scores(votes, d["runs"])
    expected = {**result, **_general(raw)}
    _check({k: y[k] for k in expected}, expected)
    return result


def report(*, save=False):
    import rtm_repair_memomasknum_data as src

    sources = (7900, 7901, 7902, 7903, 7904)
    labels = ("data", "qwen", "gemma", "policy", "score")
    d, q, g, z, y = (
        src.io.load(src.file(n, label), src.PINS[n])
        for n, label in zip(sources, labels, strict=True)
    )
    result = verify(d, (q, g), z, y)
    meta = {
        "run": 7905,
        "registration": src.REG,
        "sources": [src.PINS[n] for n in sources],
        "layout": "Rebuild all features and fit both ridge controls. Drop the position coordinates at prediction time with the full coefficients. Replay both repairs and all reader scores, including separate general-prompt checks for both displays.",
    }
    if save:
        src.io.save(src.file(7905, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
