"""One causal head, after positional encoding. All rows except i must be unchanged.

Only the replaced query and numerically unsafe queries read whole prefixes.
The old outputs and log normalizers must come from exactly the supplied Q,K,V.
This is an algebra check, not a claim that later layers remain unchanged.
"""

import json
import math

import numpy as np


def _array(x, shape):
    a = np.asarray(x, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("incorrect shape or non-finite entry")
    return a


def _inputs(q, k, v):
    if np.ndim(q) != 2 or np.ndim(v) != 2:
        raise ValueError("expected matrices for one attention head")
    n, d = np.shape(q)
    e = np.shape(v)[1]
    if min(n, d, e) <= 0:
        raise ValueError("empty matrix")
    return _array(q, (n, d)), _array(k, (n, d)), _array(v, (n, e))


def _full_row(q, k, v, i):
    logits = k[: i + 1] @ (q[i] / math.sqrt(q.shape[1]))
    if not np.isfinite(logits).all():
        raise ValueError("unrepresentable logits")
    peak = logits.max()
    with np.errstate(over="ignore", under="ignore"):
        w = np.exp(logits - peak)
    z = w.sum()
    return (w / z) @ v[: i + 1], peak + np.log(z)


def attention(q, k, v):
    """Full causal softmax outputs and per-query log normalizers."""
    q, k, v = _inputs(q, k, v)
    out, lse = np.empty_like(v), np.empty(len(q))
    for i in range(len(q)):
        out[i], lse[i] = _full_row(q, k, v, i)
    return out, lse


def _suffix(output, lse, old, new, vo, vn):
    # Let Z = exp(lse), p = exp(old)/Z. The new unnormalized numerator
    # is Z*(output - p*vo) + exp(new)*vn and its mass is Z*(1-p)+exp(new).
    # Scale both by exp(-peak) before dividing. Large p can make subtraction
    # unreliable even when an apparently finite quotient is returned.
    peak = np.maximum(lse, new)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        a, b = np.exp(lse - peak), np.exp(new - peak)
        p = np.exp(old - lse)
        mass = a * (-np.expm1(old - lse)) + b
        y = (a[:, None] * (output - p[:, None] * vo) + b[:, None] * vn) / mass[:, None]
        norm = peak + np.log(mass)
        # Conservative guards, not a formal forward-error bound. Check the
        # absolute scales too, as log(Z) may round to the largest logit.
        width = np.maximum.reduce([np.abs(lse), np.abs(old), np.abs(new)])
        unsafe = (p >= 0.99) | (width > 1e4) | ~np.isfinite(norm)
        unsafe |= ~np.isfinite(y).all(axis=1)
        size = a[:, None] * (np.abs(output) + p[:, None] * abs(vo)) + b[:, None] * abs(
            vn
        )
        unsafe |= (size > 1e4 * mass[:, None] * (1 + abs(y))).any(axis=1)
    return y, norm, unsafe


def replace_row(q, k, v, output, lse, index, new_q, new_k, new_v):
    """Return outputs, log normalizers and a boolean fallback mask.

    The edited row always uses a full prefix read and does not count as a
    numerical fallback. Inputs are not mutated. The bounds of the causal mask
    and positions must not change.
    """
    q, k, v = _inputs(q, k, v)
    n, d = q.shape
    if not isinstance(index, (int, np.integer)) or not 0 <= index < n:
        raise ValueError("invalid row")
    i = int(index)
    new_q, new_k, new_v = (
        _array(new_q, (d,)),
        _array(new_k, (d,)),
        _array(new_v, (v.shape[1],)),
    )
    out = _array(output, v.shape).copy()
    norm = _array(lse, (n,)).copy()
    fallback = np.zeros(n, dtype=bool)
    sl = slice(i + 1, None)
    scaled = q[sl] / math.sqrt(d)
    out[sl], norm[sl], fallback[sl] = _suffix(
        out[sl], norm[sl], scaled @ k[i], scaled @ new_k, v[i], new_v
    )
    qq, kk, vv = q.copy(), k.copy(), v.copy()
    qq[i], kk[i], vv[i] = new_q, new_k, new_v
    out[i], norm[i] = _full_row(qq, kk, vv, i)
    for j in np.flatnonzero(fallback):
        out[j], norm[j] = _full_row(qq, kk, vv, j)
    return out, norm, fallback


def _verify(q, k, v, i, replacements):
    old, logz = attention(q, k, v)
    y, norm, mask = replace_row(q, k, v, old, logz, i, *replacements)
    changed = [m.copy() for m in (q, k, v)]
    for matrix, row in zip(changed, replacements, strict=True):
        matrix[i] = row
    full, expected = attention(*changed)
    diff = np.max(abs(y - full))
    logdiff = np.max(abs(norm - expected))
    if max(diff, logdiff) > 1e-11:
        raise ArithmeticError("causal update failed")
    return {
        "unchanged_suffix_kv": all(
            np.array_equal(a[i + 1 :], b[i + 1 :])
            for a, b in zip((k, v), changed[1:], strict=True)
        ),
        "max_output_error": float(diff),
        "max_lse_error": float(logdiff),
        "fallback_rows": np.flatnonzero(mask).tolist(),
        "before": old.tolist(),
        "after": full.tolist(),
    }


def certificate():
    q, k, v = np.ones((3, 1)), np.zeros((3, 1)), np.array([[0.0], [3.0], [6.0]])
    witness = _verify(q, k, v, 0, ([1.0], [0.0], [3.0]))
    if (
        not witness["unchanged_suffix_kv"]
        or witness["after"][1:] == witness["before"][1:]
    ):
        raise ArithmeticError("missing output change")
    joint = _verify(
        np.array([[0.5], [1.0], [-1.0]]),
        np.array([[1.0], [0.2], [0.4]]),
        v,
        1,
        ([-0.5], [0.8], [2.0]),
    )
    dominator = _verify(
        q, np.array([[1000.0], [0.0], [0.0]]), v, 0, ([1.0], [-1000.0], [4.0])
    )
    if dominator["fallback_rows"] != [1, 2]:
        raise ArithmeticError("failed to guard dominant removal")
    return {"value_only": witness, "joint_edit": joint, "dominant_removal": dominator}


if __name__ == "__main__":
    print(json.dumps(certificate(), sort_keys=True, allow_nan=False, indent=2))
