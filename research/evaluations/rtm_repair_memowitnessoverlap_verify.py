"""R8022. Verify each tool's recheck expectation before exclusion or averaging."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memowitnessbudget_verify import _weights


def _tools(x, a):
    w, v = x["witness"], x["endpoints"]
    if (
        w.shape != (64, 2, 2, 2, 2)
        or w.dtype.kind != "i"
        or not np.isin(w, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid shared-expression preferences")
    if (
        v.shape != (2, 3, 64, 2, 2, 2, 2, 2, 8)
        or v.dtype.kind not in "iuf"
        or not np.isin(v, (-1, 0, 1)).all()
    ):
        raise ValueError("Expected two endpoints and eight readers")
    old, new = np.moveaxis(v.astype(float), -2, 0)
    np.testing.assert_array_equal(old[..., 0, :], old[..., 1, :])

    # R8016 integrates the three audits with exact integer counts. Marginalize
    # the fresh rate, but retain each tool and both orders until after routing.
    prior, gain, _ = _weights(a["tickets"], x["action"])
    gain = gain.mean(0)
    original = np.einsum("phb,mptohbr->mtor", prior, old[..., 0, :])
    update = np.zeros((2, 64, 2, 8, 6))
    for s in (0, 1):
        delta = new[..., s, :] - old[..., s, :]
        for code in (-1, 0, 1):
            masked = delta * (w[..., s] == code)[..., None]
            update += np.einsum(
                "phbv,mptohbr->mtorv", gain[..., s, code + 1, :], masked, optimize=True
            )
    return 0.5 + 0.5 * (original[..., None] + update).mean(2)


def _scores(x, a, m):
    keep = m["keep"]
    if (
        keep.shape != (3, 64)
        or keep.dtype.kind != "b"
        or not keep[0].all()
        or not keep.any(1).all()
    ):
        raise ValueError("Expected three nonempty tool masks starting with all tools")
    tools = _tools(x, a)
    # Survivors have equal weights even if entire fields are dropped.
    summary = np.stack([tools[:, row].mean(1) for row in keep], axis=1)
    return {"tools": tools, "summary": summary}


def verify(x, a, m, z):
    result = _scores(x, a, m)
    _check({k: z[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memowitnessoverlap_policy as p

    result = verify(
        p.io.load(p.budget.cal.DEST, p.PINS[8008]),
        p.io.load(p.budget.DEST, p.PINS[8014]),
        p.io.load(p.DEST, p.PINS[8020]),
        p.io.load(p.file(8021, "score"), p.PINS[8021]),
    )
    meta = {
        "run": 8022,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8008, 8014, 8020, 8021)],
        "layout": "Count signed votes per tool over both orders and all recheck rates before equally weighting the retained tools in each mask.",
    }
    if save:
        p.io.save(p.file(8022, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
