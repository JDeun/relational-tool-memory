"""R7956. Propagate probability mass into each corrected pair of observations."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memorevise_verify import _vote
from rtm_repair_memorevisebound_verify import _audit
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memoseparate_verify import _scores as _without_check
from rtm_repair_memoseparatecheck_verify import _allocation

_ERRORS = (0, 2, 5, 9)


def _allocations(d, z, prior):
    previous = _allocation(d, z)
    _check({k: prior[k] for k in previous}, previous)
    # Keep channel blocks intact, including the two interactions in each.
    a = d["testKey"][..., 0, :2, :]
    coef = z["coef"].reshape(3, 3, 19)[:, :2]
    rows = np.column_stack((np.ones(3), 1 - 2 * d["profiles"]))
    ridge = np.abs(np.einsum("...cl,pj,jcl->p...c", a, rows, coef))
    m = z["margins"]
    effect = np.abs(m[..., :1] - m[..., 14:16])
    use = np.zeros((169, 13), bool)
    choice = np.ones((2, 169, 13, 64, 2, 2, 2, 4), np.int8)
    for index, p in enumerate(previous["profile"]):
        i, j = divmod(index, 13)
        for k in range(max(i, j)):
            use[index, k] = True
            row = choice[:, index, k]
            row[..., 1] = previous["choice"][:, index, ..., 2]
            row[..., 2] = previous["choice"][:, index, ..., 0]
            if k >= min(i, j):
                # Even zero impact cannot transfer a call to an ineligible side.
                row[..., 0] = row[..., 3] = 2 if i > j else 0
            else:
                old, new = (i - k) / 14, (j - k) / 14
                row[..., 0] += _vote(
                    old * effect[:, p, ..., 0] - new * effect[:, p, ..., 1]
                )
                row[..., 3] += _vote(old * ridge[p, ..., 0] - new * ridge[p, ..., 1])
    return {
        "choice": choice,
        "use": use,
        "profile": previous["profile"],
        "rates": previous["rates"],
        "error": np.asarray(_ERRORS) / 20,
    }


def _scores(vote, prior, x):
    source = np.array(
        [[a * b for a in _audit(e, 20) for b in _audit(f, 20)] for e, f in _RATES],
        float,
    ) / float(20**24)
    checks = np.array([_audit(k, 20) for k in _ERRORS], float) / float(20**12)
    mix = source @ (x["profile"][:, None] == np.arange(3))
    base = _without_check(vote, mix)["groups"]
    groups = np.zeros((2, 16, 5, 4, 17, 6))
    groups[..., 5] = base[:, :, :, None, :]
    calls = np.zeros((5, 4))
    e, f = x["rates"].T
    errors = x["error"]
    v = vote.reshape(2, 3, 16, 8, 2, 2, 17).astype(float)
    for p in range(3):
        mask = x["profile"] == p
        likelihood = source[:, mask]
        # Each conditional policy shares the same total call probability.
        joint = likelihood[:, None, :, None] * checks[None, :, None, :] * x["use"][mask]
        mass = joint.sum((2, 3))
        calls += mass
        conditional = x["choice"].transpose(1, 2, 0, 3, 4, 5, 6, 7)[mask]
        old = (
            joint.reshape(20, -1) @ conditional.reshape(mask.sum() * 13, -1)
        ).reshape(5, 4, 2, 16, 8, 2, 2, 4) / 2
        # Rule four ignores the third audit entirely.
        unconditional = prior["choice"][..., 0].swapaxes(0, 1)[mask]
        extra = (likelihood @ unconditional.reshape(mask.sum(), -1)).reshape(
            5, 1, 2, 16, 8, 2, 2, 1
        ) / 2
        past = np.concatenate((old, np.repeat(extra, 4, axis=1)), axis=-1)
        total = np.repeat(mass[..., None], 5, axis=2)
        total[:, :, 4] = likelihood.sum(1)[:, None]
        recent = total[:, :, None, None, None, None, None, :] - past
        if recent.min() < -1e-12:
            raise ArithmeticError("Negative call probability")
        skip = mix[:, p, None, None] - total
        # Push probability into each post-check outcome. Replacing the old
        # slot marginalizes its original value, retaining the other value,
        # and similarly for the new slot. No subtraction of baseline logits.
        for truth in (0, 1):
            old = np.stack((1 - e, e), axis=1)
            new = np.stack((1 - f, f), axis=1)
            check = np.stack((1 - errors, errors), axis=1)
            if truth:
                old, new, check = old[:, ::-1], new[:, ::-1], check[:, ::-1]
            original = old[:, :, None] * new[:, None, :]
            keep_recent = np.einsum("shb,srmfdhbk->srmfdbk", original, past)
            keep_old = np.einsum("shb,srmfdhbk->srmfdhk", original, recent)
            after = np.einsum("shb,srk->srhbk", original, skip)[:, :, None, None, None]
            after = after + np.einsum("rh,srmfdbk->srmfdhbk", check, keep_recent)
            after += np.einsum("rb,srmfdhk->srmfdhbk", check, keep_old)
            if (
                np.max(
                    np.abs(after.sum((5, 6)) - mix[:, p, None, None, None, None, None])
                )
                > 1e-12
            ):
                raise ArithmeticError("Invalid post-check probabilities")
            credit = (1 + (1 - 2 * truth) * v[:, p]) / 2
            groups[..., :5] += np.einsum("srmfdhbp,mfdhbk->mfsrkp", after, credit) / 16
    return {"groups": groups, "summary": groups.mean((1, 2, 3)), "calls": calls}


def verify(d, z, prior, x, y):
    expected = _allocations(d, z, prior)
    _check({k: x[k] for k in expected}, expected)
    result = _scores(z["vote"], prior, expected)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memoseparaterisk_policy as p

    sources = (7945, 7948, 7951, 7954, 7955)
    paths = (
        p.src.DEST,
        p.src.file(7948, "policy"),
        p.parent.file(7951, "policy"),
        p.file(7954, "policy"),
        p.file(7955, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7956,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Rebuild all three-audit choices including eligibility ties. Sum probability mass for each corrected pair after marginalizing the replaced slot. Check six policy scores and shared call probabilities.",
    }
    if save:
        p.io.save(p.file(7956, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
