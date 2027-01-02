"""Audit R8601 from historical inputs with an independent kernel ridge solve."""

import numpy as np
import rtm_repair_memodayselect_data as previous
from rtm_repair_memodaygain_policy import estimates
from rtm_repair_memodayscope_math import _get


def _eligible(marked, pairs, target):
    """Rebuild first occurrences in arrival order and reject conflicting labels."""
    if (
        np.shape(marked) != (256,)
        or np.shape(pairs) != (32, 2)
        or np.shape(target) != (256, 32)
        or (pairs[:, 0] == pairs[:, 1]).any()
    ):
        raise ValueError("Expected 256 historical notices and 32 distinct pairs")
    labels, keep = {}, []
    for i, (text, days) in enumerate(zip(marked, target, strict=True)):
        sign = 1 if days[0] == pairs[0, 0] else -1
        if not np.array_equal(days, pairs[:, int(sign < 0)]):
            raise ValueError("Conflicting source across orders")
        if text not in labels:
            keep.append(i)
            labels[text] = sign
        elif labels[text] != sign:
            raise ValueError("Conflicting source for identical notices")
    if len(keep) != 128:
        raise ValueError("Expected 128 distinct calibration notices")
    return np.asarray(keep), np.asarray(list(labels.values()))


def _unit(a):
    length = np.sqrt(np.einsum("ij,ij->i", a, a))
    return a / np.where(length == 0, 1, length)[:, None]


def _joined(h, f, mu):
    return np.concatenate((_unit(h - mu[0]), _unit(f - mu[1])), axis=1) / np.sqrt(2)


def _solve(kernel, labels):
    """The last row constrains the dual coefficients to sum to zero."""
    n, m = labels.shape
    matrix = np.ones((n + 1, n + 1))
    matrix[:n, :n] = kernel + np.eye(n)
    matrix[-1, -1] = 0
    solution = np.linalg.solve(matrix, np.vstack((labels, np.zeros((1, m)))))
    # Constant labels have a known exact intercept and all scores tie.
    flat = np.ptp(labels, axis=0) == 0
    solution[:-1, flat] = 0
    solution[-1, flat] = labels[0, flat]
    return solution[:-1], solution[-1]


def _terms(margin):
    t = np.tanh(margin)
    return np.column_stack((np.where(margin < 0, -1, 1), abs(t), t))


def _gram(base, left, right):
    # <[x,sx,s,|t|,t],[x',s'x',s',|t'|,t']> without building either feature matrix.
    return base * (1 + np.outer(left[:, 0], right[:, 0])) + left @ right.T


def _rebuild(x, z, first, dual, signs, query):
    gram = x @ x.T
    cross = z @ x.T
    beta, intercept = _solve(gram, signs[:, None])
    direct = (cross @ beta + intercept).ravel()
    model = {
        "direct": (x.T @ beta).ravel(),
        "intercept": intercept[0],
        "weight": np.empty((3, 11, 2 * x.shape[1] + 3, 2)),
        "bias": np.empty((3, 11, 2)),
    }
    utility = np.empty((*query.shape, 2))
    for i in np.ndindex(3, 11):
        a, b = _terms(first[i]), _terms(query[i])
        before = a[:, 0]
        after = np.where(dual[i] < 0, -1, 1)
        labels = np.column_stack((signs * (after - before), 1 - signs * before)) / 2
        alpha, bias = _solve(_gram(gram, a, a), labels)
        utility[i] = _gram(cross, b, a) @ alpha + bias
        model["weight"][i] = np.vstack(
            (x.T @ alpha, x.T @ (before[:, None] * alpha), a.T @ alpha)
        )
        model["bias"][i] = bias
    return utility, direct, model


def _mask(score):
    groups = np.moveaxis(score, -1, 2).reshape(3, 11, 2, 32, 8)
    order = np.argsort(-groups, axis=-1, kind="stable")
    return np.argsort(order, axis=-1) < 2


def check(raw, episodes, name, first):
    """Use historical labels to fit, then score new single-view features only."""
    j = previous.MODELS.index(name)
    public, old, training, frozen, prior = [
        previous.read(n) for n in (8584, 8585, 8586 + j, 8588, 8589)
    ]
    ids, labels = _eligible(public["marked"], old["test"], prior["target"])
    np.testing.assert_array_equal(ids, episodes["calibrationRows"], strict=True)
    prefix = name + "_"
    for k, v in old.items():
        if k.startswith((prefix, "train")):
            np.testing.assert_array_equal(v, episodes[k], strict=True, err_msg=k)
    for k, v in training.items():
        if k.startswith(("s0_", "s1_", "s2_", "mean_")) or k in (
            "orientation",
            "params",
        ):
            np.testing.assert_array_equal(
                v, episodes[prefix + "single_" + k], strict=True, err_msg=k
            )
            np.testing.assert_array_equal(v, raw[k], strict=True, err_msg=k)
    width = training["single_h"].shape[1]
    h, f = (
        _get(training, "single_" + k, (384, width))[ids + 128] for k in ("h", "final")
    )
    a, b = (_get(raw, "single_" + k, (384, width))[128:] for k in ("h", "final"))
    cal, paired = (
        _get(frozen, k, (2, 3, 11, 256))[j][:, :, ids] for k in ("single", "dual")
    )
    query = _get({"first": first}, "first", (3, 11, 256))
    center = np.stack((h.mean(0), f.mean(0)))
    utility, direct, model = _rebuild(
        _joined(h, f, center), _joined(a, b, center), cal, paired, labels, query
    )
    model["center"] = center
    # The timed paired H reader uses the original 128 training differences,
    # a smaller penalty, and no intercept. Check its coefficients separately.
    train = _get(training, "h", (384, width))[:128]
    model["ridgeMean"] = train.mean(0)
    rows = _unit(train - model["ridgeMean"])
    signs = np.where(old["trainY"][:, 0] == old["train"][0, 0], 1, -1)
    np.testing.assert_array_equal(
        old["trainY"], old["train"].T[(signs < 0).astype(int)]
    )
    np.testing.assert_array_equal(frozen["signs"], signs)
    model["ridge"] = rows.T @ np.linalg.solve(rows @ rows.T + 0.01 * np.eye(128), signs)
    stored = {
        k: _get(episodes, prefix + "gain_" + k, np.shape(v)) for k, v in model.items()
    }
    discrepancy = max(np.max(np.abs(stored[k] - v)) for k, v in model.items())
    saved, control = estimates(raw, query, episodes, name)
    error = max(np.max(np.abs(saved - utility)), np.max(np.abs(control - direct)))
    within = (
        error < 1e-9
        and discrepancy < 1e-9
        and np.array_equal(_mask(saved), _mask(utility))
        and np.array_equal(control >= 0, direct >= 0)
    )
    return {
        "utility": utility,
        "direct": direct,
        "fitError": np.asarray(error),
        "within": np.asarray(within),
    }
