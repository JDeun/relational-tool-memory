"""Refit the two centered-axis branches after independent scenario revisions.

Run with a single BLAS thread. Variants are evaluated sequentially.
"""

import numpy as np
import rtm_repair_memodaydory_axis_fit as axis


def _require(a, shape, dtype, name):
    if (
        type(a) is not np.ndarray
        or a.dtype != dtype
        or a.shape != shape
        or not np.isfinite(a).all()
    ):
        raise ValueError(f"Invalid {name} array")


def _validate(train, test, yes, groups, kinds, z):
    for h in (train, test):
        if type(h) is not np.ndarray or h.ndim != 3 or not h.size:
            raise ValueError("Expected nonempty paired states")
    n, width = len(train), train.shape[2]
    _require(train, (n, 2, width), np.float32, "training")
    _require(test, (len(test), 2, width), np.float32, "query")
    _require(yes, (n, 2), np.bool_, "responses")
    _require(groups, (n,), np.int64, "groups")
    _require(kinds, (n,), np.int64, "kinds")
    if (groups < 0).any() or not np.isin(kinds, (0, 1)).all():
        raise ValueError("Invalid scenario or question ID")
    ids = np.unique(groups)
    for group in ids:
        for kind in (0, 1):
            pair = yes[(groups == group) & (kinds == kind)]
            if len(pair) != 2 or not np.array_equal(pair[0], pair[1]):
                raise ValueError("Expected two matching translations per question")
    _require(z, (1 + 17 * len(ids), len(test)), np.float64, "held relations")
    return ids


def _variants(yes, groups, kinds, ids):
    yield -1, -2, slice(None), yes, True
    for group in ids:
        selected = groups == group
        yield group, -1, ~selected, yes[~selected], False
        shifts = 2 * kinds[selected, None] + np.arange(2)
        for code in range(16):
            labels = yes.copy()
            labels[selected] = ((code >> shifts) & 1) != 0
            yield group, code, slice(None), labels, np.array_equal(labels, yes)


def _same(x, y):
    return x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()


def stress(train, test, yes, groups, kinds, z):
    """Refit from the original evidence for each deletion and label replacement."""
    ids = _validate(train, test, yes, groups, kinds, z)
    p = np.empty(z.shape, dtype=np.float64)
    manifest = np.empty((len(z), 2), dtype=np.int64)
    restored = np.empty(len(z), dtype=bool)
    for v, (group, code, keep, labels, original) in enumerate(
        _variants(yes, groups, kinds, ids)
    ):
        manifest[v] = group, code
        restored[v] = original
        if len(labels):
            params = axis.fit(train[keep], labels, "centered")
        else:
            # Deleting the only scenario leaves two empty ridge problems.
            shape = (2, train.shape[-1] + 1)
            params = np.zeros(shape, np.float32), np.zeros(shape, np.float64)
        signs = np.where(z[v] > 0, -1, 1)
        p[v] = axis.predict(test, signs, params)
        if v == 0:
            baseline = tuple(a.copy() for a in params)
        elif original:
            if not np.array_equal(z[v], z[0]):
                raise ValueError("Restored labels require the original relation scores")
            if not _same(p[0], p[v]) or not all(
                _same(a, b) for a, b in zip(params, baseline, strict=True)
            ):
                raise ArithmeticError(
                    "Restoration changed axis weights, centers or scores"
                )
    return {"p": p, "manifest": manifest, "restored": restored}


def _normalized(x):
    lengths = np.sqrt(np.sum(x * x, axis=1))
    return x / np.maximum(1e-12, lengths[:, None])


def _basis(h):
    # Independently form both possible signed designs. Only the same-label
    # branch has a nonzero intercept before the second normalization.
    a, b = (_normalized(h[:, j].astype(np.float64)) for j in range(2))
    return (
        _normalized(np.column_stack((a + b, np.full(len(h), 2.0)))),
        _normalized(np.column_stack((a - b, np.zeros(len(h))))),
    )


def _svd(train, test, keep, answers, relation):
    result = np.zeros(len(relation), dtype=np.float64)
    target = answers.astype(np.float64) * 2.0 - 1.0
    opposite = target[:, 0] * target[:, 1] < 0
    for branch in (0, 1):
        chosen = keep & (opposite == branch)
        if not chosen.any():
            continue
        query = (relation > 0) == branch
        x, q = train[branch][chosen], test[branch][query]
        if branch == 0:
            mean = x.mean(axis=0)
            x, q = _normalized(x - mean), _normalized(q - mean)
        u, singular, vt = np.linalg.svd(x, full_matrices=False)
        factors = singular / (1.0 + singular**2)
        w = vt.T @ (factors * (u.T @ target[chosen, 0]))
        result[query] = q @ w.astype(np.float32).astype(np.float64)
    return result


def audit(train, test, yes, groups, kinds, z, raw):
    """Independently decode edits and replay every branch via thin SVD."""
    ids = _validate(train, test, yes, groups, kinds, z)
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Expected a revision result dictionary")
    _require(raw.get("p"), z.shape, np.float64, "axis scores")
    _require(raw.get("manifest"), (len(z), 2), np.int64, "manifest")
    _require(raw.get("restored"), (len(z),), np.bool_, "restoration")
    x, q = _basis(train), _basis(test)
    error = 0.0
    for v, scores in enumerate(raw["p"]):
        keep = np.ones(len(yes), dtype=bool)
        labels = yes.copy()
        group, code = -1, -2
        if v:
            index, slot = divmod(v - 1, 17)
            group, code = ids[index], slot - 1
            if code == -1:
                keep[groups == group] = False
            else:
                bits = [digit == "1" for digit in f"{code:04b}"[::-1]]
                for i in np.flatnonzero(groups == group):
                    labels[i] = bits[:2] if kinds[i] == 0 else bits[2:]
        if tuple(raw["manifest"][v]) != (group, code):
            raise ValueError(f"Unexpected manifest at variant {v}")
        original = bool(keep.all() and np.array_equal(labels, yes))
        if raw["restored"][v] != original:
            raise ValueError(f"Unexpected restoration flag at variant {v}")
        if original and (
            not np.array_equal(z[v], z[0]) or not _same(scores, raw["p"][0])
        ):
            raise ValueError(f"Restored outputs differ at variant {v}")
        reference = _svd(x, q, keep, labels, z[v])
        error = max(error, float(np.abs(reference - scores).max()))
        if not np.allclose(scores, reference, atol=2e-11, rtol=2e-11):
            raise ValueError(f"SVD score mismatch at variant {v}")
        if not np.array_equal(np.sign(scores), np.sign(reference)):
            raise ValueError(f"Sign mismatch at variant {v}")
        if not np.array_equal(np.abs(scores) >= 0.25, np.abs(reference) >= 0.25):
            raise ValueError(f"Threshold mismatch at variant {v}")
    return {
        "variants": len(z),
        "groups": len(ids),
        "pairs": len(test),
        "restored": int(raw["restored"].sum()),
        "maxScoreError": error,
        "signExact": True,
        "thresholdExact": True,
        "restoredExact": True,
        "verified": True,
    }
