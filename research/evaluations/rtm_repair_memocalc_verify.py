"""R7827. Replay integer expressions and independently score paired outputs."""

import ast
from itertools import permutations
from math import prod

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memoeditmap_feature import difference, signature
from rtm_repair_memofactor_verify import _values


def _ops(a, b):
    if a is None:
        return (None,) * 9
    low, rem = divmod(a, b) if b else (None, None)
    high = low + (rem != 0) if b else None
    return a + b, a - b, a * b, abs(a - b), low, high, rem, min(a, b), max(a, b)


def _bank(x):
    # Fix a column per expression. Invalid operations still occupy their
    # column so the same hypothesis is compared at all three inputs.
    n = len(x)
    low, rem = divmod(sum(x), n)
    simple = (
        *x,
        sum(x),
        prod(x),
        min(x),
        max(x),
        max(x) - min(x),
        low,
        low + (rem != 0),
        n,
        len(set(x)),
        n - x.count(0),
    )
    pairs, nested = [], []
    for i, j in permutations(range(n), 2):
        results = _ops(x[i], x[j])
        pairs.extend(results)
        for k, operand in enumerate(x):
            if k != i and k != j:
                for left in results:
                    nested.extend(_ops(left, operand))
    return simple, pairs, nested


def _support(rows):
    inputs = [ast.literal_eval(str(x)) for x in rows[:, 0]]
    if len({len(x) for x in inputs}) != 1:
        raise ValueError("Inconsistent input arity")
    h, p, q = np.asarray(rows[:, 1:], dtype=np.int64)
    counts = np.zeros((2, 4, 3, 2), dtype=np.int64)
    for group, bank in enumerate(zip(*map(_bank, inputs), strict=True)):
        old, probe, future = np.asarray(bank)
        for version in range(2):
            a = old == h[version]
            b = probe == p[version]
            conflict = old == h[1 - version]
            matches = np.stack((a, b, a & b, conflict & b))
            counts[version, :, group] = matches.astype(np.int64) @ (
                future[:, None] == q
            )
    return np.stack((counts, counts[..., ::-1]), axis=2)


def _individual(rows):
    # Replay the archived ten channels separately for each observed reply.
    options = [signature(rows[2, 0], y) for y in rows[2, 1:]]
    a, b = [
        np.stack([difference(signature(x, y), options) for y in outputs])
        for x, *outputs in rows[:2]
    ]
    return np.stack((a, b, (a + b) / 2, (a[::-1] + b) / 2), axis=1)


def _evidence(d):
    runs = np.asarray(d["runs"])
    if runs.shape != (64, 3, 3):
        raise ValueError("Expected two versions and three inputs per tool")
    counts = np.stack([_support(rows) for rows in runs])
    np.testing.assert_array_equal(d["support"], counts)
    left, right = np.moveaxis(counts.astype(float), -1, 0)
    strength = (left - right) / np.maximum(1, left + right)
    features = np.stack(
        (strength, np.log1p(left) - np.log1p(right), (left > 0) * 1.0 - (right > 0)),
        axis=-1,
    )
    key = _values(d["testKey"], (64, 2, 4, 2, 19))
    np.testing.assert_allclose(key[..., 0, :], -key[..., 1, :], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        key[..., 10:], features.reshape(*key.shape[:-1], 9), rtol=0, atol=1e-12
    )
    individual = np.stack([_individual(s) for s in runs])
    np.testing.assert_allclose(key[..., 0, :10], individual, rtol=0, atol=1e-12)
    return counts[..., 0, :, :], np.concatenate(
        (individual, features[..., 0, :, :].reshape(64, 2, 4, 9)), axis=-1
    )


def _controls(d):
    counts, key = _evidence(d)
    x = _values(d["trainKey"], (480, 19))
    y = np.asarray(d["trainTarget"], dtype=float)
    if y.shape != (480,) or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid training targets")
    # Appending identity rows gives the unit penalty without forming X^T X.
    coef = np.linalg.lstsq(
        np.vstack((x, np.eye(19))), np.r_[1 - 2 * y, np.zeros(19)], rcond=None
    )[0]
    old = key[..., :10] @ _values(d["coef"], (10,))
    simple = old
    for i in reversed(range(3)):
        # A group with equal nonzero support must tie and still block later groups.
        simple = np.where(counts[..., i, :].any(-1), key[..., 10 + 3 * i], simple)
    return np.stack((old, key @ coef, simple), axis=-1)


def decisions(d, raw, z):
    if len(raw) != 2:
        raise ValueError("Expected two model runs")
    control = _controls(d)
    margins = np.empty((2, 64, 2, 4, 9))
    for idx, r in enumerate(raw):
        x = _values(r["logits"], (64, 2, 4, 2, 6, 2))
        margins[idx, ..., :6] = (
            np.diff(x, axis=-1)[..., 0] * np.array([[-0.5], [0.5]])
        ).sum(-2)
    margins[..., 6:] = control
    votes = np.where(abs(margins) > 1e-12, np.sign(margins), 0).astype(np.int8)
    np.testing.assert_array_equal(votes[:, ::4, 0, 0], votes[:, ::4, 1, 0])
    _check(
        {"margins": z["margins"], "vote": z["vote"]},
        {"margins": margins, "vote": votes},
    )
    return votes


def recount(votes):
    # Score in integer half-points. Four tools and two versions form one family.
    points = 1 + votes * np.array([1, -1])[:, None, None]
    return {
        "groups": points.reshape(2, 16, 4, 2, 4, 9).sum((2, 3)) / 16,
        "ties": (votes == 0).reshape(2, 16, 4, 2, 4, 9).sum((2, 3)) / 8,
        "overall": points.sum((1, 2)) / 256,
        "ambiguous": points[:, ::4].sum((1, 2)) / 64,
    }


def verify(d, raw, z, y):
    metrics = recount(decisions(d, raw, z))
    _check({key: y[key] for key in metrics}, metrics)
    return metrics


def report(*, save=False):
    import rtm_repair_memocalc_data as src

    sources = (7822, 7823, 7824, 7825, 7826)
    labels = ("data", "qwen", "gemma", "policy", "score")
    d, q, g, z, y = (
        src.io.load(src.file(n, label), src.PINS[n])
        for n, label in zip(sources, labels, strict=True)
    )
    result = verify(d, [q, g], z, y)
    metadata = {
        "run": 7827,
        "registration": src.REG,
        "sources": [src.PINS[n] for n in sources],
        "layout": "Enumerate matching expressions across all three inputs. Replay old scores, augmented ridge, simplest supported rule, six model paths and family accuracy, ties and ambiguous cases.",
    }
    if save:
        src.io.save(src.file(7827, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
