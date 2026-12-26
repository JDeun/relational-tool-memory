"""R7887. Rebuild value hypotheses, both ridge controls and corrected readouts."""

from ast import literal_eval
from fractions import Fraction
from itertools import combinations, permutations, product
from math import asinh

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memocalc_verify import _individual, _support
from rtm_repair_memofactor_verify import _values
from rtm_repair_memopick_verify import _mass
from rtm_repair_memorevise_verify import _paired, _trace, _vote
from rtm_repair_memorevisejoint_verify import _scores as _joint_scores


def _record(x, y, q, a, b):
    # Use exact rational predictions through the relative-error calculation.
    if len(x) != len(q) or not 2 <= len(x) <= 5 or min(*x, *q) <= 0 or a == b:
        raise ValueError("Invalid observation or alternatives")
    sign = 1 if a > b else -1

    def g(z):
        return asinh(z) / 8

    padded = (*x, *(0,) * (5 - len(x)), *q, *(0,) * (5 - len(q)))
    values = np.array(
        [
            sign,
            sign * g(y),
            sign * (g(a) + g(b)) / 2,
            g(a) - g(b),
            *(sign * g(v) for v in padded),
        ]
    )
    ratios = [Fraction(v, u) for u, v in zip(x, q, strict=True)]
    diff = [v - u for u, v in zip(x, q, strict=True)]
    hypotheses = (
        [y],
        [y + s * d for d in diff for s in (-1, 1)],
        [y * r for r in ratios],
        [
            y + s * u + t * v
            for u, v in combinations(diff, 2)
            for s, t in product((-1, 1), repeat=2)
        ],
        [y * u * v for u, v in combinations(ratios, 2)],
        [y * u / v for u, v in permutations(ratios, 2)],
    )
    errors = tuple(
        np.array(
            [
                [float(Fraction(abs(p - c), 1 + abs(p) + abs(c))) for p in group]
                for c in (a, b)
            ]
        )
        for group in hypotheses
    )
    return values, errors


def _extension(*observations):
    values, errors = zip(*observations, strict=True)
    result = list(np.mean(values, axis=0))
    for group in zip(*errors, strict=True):
        # A hypothesis must explain both records with the SAME operands.
        e = np.mean(group, axis=0)
        a, b = e.min(1)
        smoothing = np.exp(-16 * e).mean(1)
        result.extend(
            (
                b - a,
                np.exp(-16 * a) - np.exp(-16 * b),
                np.exp(-256 * a) - np.exp(-256 * b),
                smoothing[0] - smoothing[1],
            )
        )
    return np.array(result)


def _panel(runs):
    runs = np.asarray(runs)
    if runs.shape != (64, 3, 3):
        raise ValueError("Expected two records and a query per tool")
    key = np.empty((64, 2, 2, 2, 3, 57))
    counts = np.empty((64, 2, 2, 2, 3, 3, 2), np.int64)
    for i, rows in enumerate(runs):
        inputs = [literal_eval(str(s)) for s in rows[:, 0]]
        replies = rows[:, 1:].astype(int).tolist()
        memories = [
            [_record(x, y, inputs[2], *replies[2]) for y in pair]
            for x, pair in zip(inputs[:2], replies[:2], strict=True)
        ]
        old = _individual(rows)
        support = _support(rows)[:, :, 0]
        for h, b in np.ndindex(2, 2):
            # R7827 records in the fourth slot use mismatched versions and
            # index the pair by the implementation replying at input two.
            which = ([h, b, b], [0, 1, 2 + int(h != b)])
            present = support[which]
            a, c = np.moveaxis(present, -1, 0)
            short = np.stack(
                (
                    (a - c) / np.maximum(1, a + c),
                    np.log1p(a) - np.log1p(c),
                    np.sign(a) - np.sign(c),
                ),
                axis=-1,
            )
            first, second = memories[0][h], memories[1][b]
            extra = np.stack(
                (_extension(first), _extension(second), _extension(first, second))
            )
            full = np.column_stack((old[which], short.reshape(3, 9), extra))
            key[i, 0, h, b] = full
            counts[i, 0, h, b] = present
            key[i, 1, b, h] = full[[1, 0, 2]]
            counts[i, 1, b, h] = present[[1, 0, 2]]
    return np.stack((key, -key), axis=4), np.stack((counts, counts[..., ::-1]), axis=4)


def _close(actual, expected, key):
    np.testing.assert_allclose(
        _values(actual, expected.shape), expected, rtol=0, atol=1e-11, err_msg=key
    )


def _ridge(key, mass):
    x = key.reshape(1024, -1)
    p = x.shape[1]
    weight = np.sqrt(4 * mass.sum(1))
    label = (mass[:, 0] - mass[:, 1]) / mass.sum(1)
    a = np.vstack((x * weight[:, None], np.eye(p)))
    return np.linalg.lstsq(a, np.r_[weight * label, np.zeros(p)], rcond=None)[0]


def _controls(d):
    train, _ = _panel(d["trainRuns"])
    test, counts = _panel(d["runs"])
    train = train.reshape(1024, 3, 57)
    mass = _mass()
    for k, expected in (("trainKey", train), ("testKey", test), ("trainMass", mass)):
        _close(d[k], expected, k)
    np.testing.assert_array_equal(d["support"], counts)
    coef = _ridge(train, mass)
    old_coef = _ridge(train[..., :19], mass)
    key = test[..., 0, :, :]
    ridge = key.reshape(64, 2, 2, 2, 171) @ coef
    old = key[..., :19].reshape(64, 2, 2, 2, 57) @ old_coef
    simple = key[..., 1:, :10] @ _values(d["coef"], (10,))
    for group in reversed(range(3)):
        present = counts[..., 0, 1:, group, :].any(-1)
        simple = np.where(present, key[..., 1:, 10 + 3 * group], simple)
    return (
        coef,
        old_coef,
        np.concatenate((ridge[..., None], old[..., None], simple), -1),
    )


def decisions(d, raw, z):
    if len(raw) != 2:
        raise ValueError("Expected two backbones")
    coef, old, controls = _controls(d)
    margins = np.empty((2, 64, 2, 2, 2, 17))
    margins[..., 13:] = controls
    for i, r in enumerate(raw):
        logits = _values(r["logits"], (64, 2, 2, 2, 2, 13, 2))
        # Reuse live and two corrected-logit checks on the primary path.
        margins[i, ..., :12] = _trace({**r, "logits": logits[..., :12, :]})
        margins[i, ..., 12:13] = _paired(logits[..., 12:, :])
    for k, expected in (("margins", margins), ("coef", coef), ("oldCoef", old)):
        _close(z[k], expected, k)
    votes = _vote(margins)
    _check({"vote": z["vote"]}, {"vote": votes})
    return votes


def _corrections(votes, runs):
    usable = runs[:, :2, 1] != runs[:, :2, 2]
    out = np.zeros((2, 16, 2, 17, 4))
    for slot in range(2):
        keep = usable[:, [slot, 1 - slot]]
        np.testing.assert_array_equal(keep.reshape(16, 8).sum(1), 6)
        for t in range(2):
            after = 1 + (1 - 2 * t) * votes[:, :, :, t, t]
            before = 1 + (1 - 2 * t) * votes[:, :, :, t ^ (slot == 0), t ^ (slot == 1)]
            delta = after - before
            points = np.stack(
                (before, after, delta.clip(min=0), (-delta).clip(min=0)), axis=-1
            )
            out[:, :, slot] += points[:, keep].reshape(2, 16, 6, 17, 4).sum(2)
    # Six changing slots, two truths and two half-points per correct answer.
    return out / 24


def verify(d, raw, z, y):
    votes = decisions(d, raw, z)
    result = _joint_scores(votes)
    del result["flips"]
    result["corrections"] = _corrections(votes, d["runs"])
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memoprecise_data as src

    sources = (7882, 7883, 7884, 7885, 7886)
    labels = ("data", "qwen", "gemma", "policy", "score")
    d, q, g, z, y = (
        src.io.load(src.file(n, label), src.PINS[n])
        for n, label in zip(sources, labels, strict=True)
    )
    if "trainRuns" not in d:
        import rtm_repair_memocalc_data as dev

        d = {**d, "trainRuns": src.io.load(dev.DEST, src.PINS[7822])["runs"]}
        sources = (7822, *sources)
    result = verify(d, (q, g), z, y)
    meta = {
        "run": 7887,
        "registration": src.REG,
        "sources": [src.PINS[n] for n in sources],
        "layout": "Rebuild both panels with rational predictions and aligned hypothesis errors. Refit both ridge controls. Replay live and repaired outputs, four error regimes and per-slot gains and losses.",
    }
    if save:
        src.io.save(src.file(7887, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
