"""R7857. Verify the two strict inequalities before reverting to the older observation."""

import numpy as np
import rtm_repair_memopickrisk_verify as risk
from rtm_repair_apimemo_verify import _check


def _choose(old, new, a, b, margin):
    # Old and new estimates here are signed (2p-1). The additional
    # probability margin and its tolerance must therefore both double.
    trusted = (old - new) > 2 * (margin + 1e-12)
    stronger = old * a - new * b > 1e-12
    return trusted & stronger


def _override(strength):
    past, mixed, mass = risk._audit()
    early, recent = np.indices((9, 5)).reshape(2, 45)
    short = (recent - 2) / 3
    pooled = (early + recent - 6) / 7
    left, right = strength.reshape(-1, 2).T
    decisions = []
    for estimate, margin in ((mixed, 0), (short, 0), (pooled, 0), (mixed, 0.10)):
        take = _choose(
            past[:, None], estimate, left[:, None, None], right[:, None, None], margin
        )
        # Integrate the intersection over the common audit history. The
        # two requirements are correlated even given source accuracy.
        results = take.reshape(-1, 585) @ mass.reshape(585, 20)
        decisions.append(
            results.reshape(64, 2, 2, 2, 2, 2, 5).transpose(4, 0, 1, 2, 3, 5, 6)
        )
    return np.stack(decisions, -1).clip(0.0, 1.0)


def verify(d, z, reference, x, y):
    strength, majority = risk._evidence(d)
    base = risk._override(strength)
    _check({"older": reference["older"]}, {"older": base})
    guarded = _override(strength)
    _check({"older": x["older"]}, {"older": guarded})
    # The first rule requires both original tests on the same draw. The
    # larger margin can only reduce how often it reverts to old evidence.
    if (guarded[..., 0] > base[..., :2].min(-1) + 1e-12).any() or (
        guarded[..., 3] > guarded[..., 0] + 1e-12
    ).any():
        raise ValueError("Invalid nested gate probabilities")
    groups = risk._score(z, majority, guarded)["groups"]
    prior = risk._score(z, majority, base)["groups"]
    groups[..., 4:7] = prior[..., [0, 1, 4]]
    result = {"groups": groups, "summary": groups.mean((2, 3, 4))}
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memopickguard_policy as p

    sources = (7840, 7843, 7852, 7855, 7856)
    paths = (
        p.src.DEST,
        p.src.file(7843, "policy"),
        p.prior.DEST,
        p.DEST,
        p.file(7856, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7857,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Rebuild reliability and strength guards jointly over audit histories. Check the earlier baseline and nested margins, then recompute conditional family scores and means.",
    }
    if save:
        p.io.save(p.file(7857, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
