"""Independent NumPy replay of the evidence, sparse shifts and retained states.

Native projection matrices do not travel with the trace. Check the choice from
the stored row banks and the nonlinear and first-order preactivation identities,
then resume at the recorded h6 and Q/K endpoints. No original tensor is exported.
"""

from collections import defaultdict
from math import factorial

import numpy as np
from rtm_repair_memodaydory_ladder_text import contexts
from rtm_repair_memodaydory_switch_route import ARMS


def _equal(a, b, name):
    if not np.array_equal(a, b):
        raise ArithmeticError(f"Mismatch in {name}")


def _close(a, b, name, tolerance=2e-6):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or not np.allclose(a, b, rtol=tolerance, atol=tolerance):
        raise ArithmeticError(f"Mismatch in {name}")
    return float(np.abs(a - b).max())


def _predict(rows, target):
    # Integrate each cell under a uniform Bernoulli prior. Each row is a
    # separate ordered observation so the integral has no binomial factor.
    mass = []
    signs = []
    for mask in range(16):
        table = defaultdict(lambda: [0, 0])
        for (x, s), y in rows.items():
            table[(2 * x + s) & mask][y] += 1
        prob = 1.0
        for f, p in table.values():
            prob *= factorial(f) * factorial(p) / factorial(f + p + 1)
        mass.append(prob)
        bins = [table[(2 * target + k) & mask] for k in (0, 1)]
        signs.append([(p - f) / (p + f + 2) for f, p in bins])
    w = np.array(mass) / sum(mass)
    return w, w @ np.array(signs)


def _prior(xs, labels, i, mode):
    target = xs[i]
    other = [j for j in range(6) if j != i]
    rows = {(xs[j], k): int(labels[j, k]) for j in other for k in (0, 1)}
    first = xs[other[0]]
    if mode == "edited":
        rows[first, 0] ^= 1
    elif mode == "withdrawn":
        del rows[first, 0]
    mass, _ = _predict(rows, target)
    error = 0.0
    weights = np.zeros((2, 6))
    outcomes = np.zeros((2, 6))
    for j in other:
        x = xs[j]
        _, prediction = _predict({k: v for k, v in rows.items() if k[0] != x}, x)
        for s in (0, 1):
            if (x, s) in rows:
                outcomes[s, j] = 2 * rows[x, s] - 1
                error += (prediction[s] - outcomes[s, j]) ** 2
        if (x, 0) not in rows:
            continue
        group = rows[x, 0] ^ rows[x, 1]
        for m, p in enumerate(mass):
            if m % 2 == group and (x & (m // 2)) == (target & (m // 2)):
                weights[group, j] += p
    pooled = (weights.sum(0) > 0).astype(float)
    pooled /= pooled.sum()
    totals = weights.sum(1)
    prob = totals / totals.sum()
    coeff = weights / np.where(totals[:, None] > 0, totals[:, None], 1)
    vote = outcomes @ coeff.T
    coeff[totals == 0] = pooled
    return {
        "mass": mass,
        "pooled": pooled,
        "coeff": coeff,
        "vote": vote,
        "prob": prob,
        "trust": max(0.0, 1 - error / (2 * len(rows))),
    }


def _episode(heads, h, ys, t, mode, xs):
    base = mode + "_"
    for i in range(6):
        stats = _prior(xs, ys[t], i, mode)
        for key, expected in stats.items():
            _close(heads[base + key][t, i], expected, base + key, 1e-7)
    # Preserve the persisted FP32 tie order after independently checking the priors.
    slots = []
    votes = []
    choices = []
    signals = []
    for i, language, k in np.ndindex(6, 2, 2):
        vote = heads[base + "vote"][t, i, k]
        strength = vote * heads[base + "prob"][t, i]
        trust = heads[base + "trust"][t, i]
        coeff = heads[base + "coeff"][t, i]
        if np.any(coeff[:, i] != 0):
            raise ArithmeticError("Retained target memory")
        memories = coeff.astype(float) @ h[t, :, language, k].astype(float)
        slots.append(np.vstack((memories, h[t, i, language, k])))
        votes.append([vote[0], vote[1], strength.sum()])
        signals.append(trust * np.vstack((np.diag(vote), strength)))
        choices.append(int(np.argmax(np.abs(strength))) if trust > 0 else 2)
    return np.stack(slots), np.stack(signals), np.array(choices), np.array(votes)


def _unit(x):
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norms == 0, 1, norms)


def _bridge(endpoint, heads, t):
    x = _unit(endpoint.astype(float))
    shift = ((x - heads["center"][t]) @ heads["left"][t]) @ heads["right"][t]
    return heads["scale"][t] * _unit(x + heads["residual"][t] + shift)


def _weights(q, k):
    y = np.einsum("...d,...jd->...j", q.astype(float), k.astype(float)) / np.sqrt(
        q.shape[-1]
    )
    e = np.exp(y - y.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _gate(pre, delta):
    z, d = pre.astype(float), delta.astype(float)
    y = z + d
    exact = np.maximum(y, 0) ** 2
    tangent = np.maximum(z, 0) ** 2 + 2 * np.maximum(z, 0) * d
    # Squared ReLU is convex. Resolve its Taylor remainder by sign region.
    residual = np.where(
        z > 0, np.where(y > 0, d * d, -z * (z + 2 * d)), np.where(y > 0, y * y, 0)
    )
    _close(exact, tangent + residual, "nonlinearity", 1e-10)
    crossing = (z > 0) != (y > 0)
    return {
        "entered": int(((z <= 0) & (y > 0)).sum()),
        "exited": int(((z > 0) & (y <= 0)).sum()),
        "crossingRows": int(crossing.any((-2, -1)).sum()),
        "changedRows": int((residual != 0).any((-2, -1)).sum()),
        "maxRemainder": float(residual.max()),
    }


def _distance(a, b):
    d = (a.astype(float) - b.astype(float)).reshape(192, -1)
    return {
        "differentRows": int(np.any(d != 0, axis=1).sum()),
        "maxAbs": float(np.abs(d).max()),
        "medianL2": float(np.median(np.linalg.norm(d, axis=1))),
    }


def _labels(heads):
    other = heads["labels"]
    if other.shape != (8, 7, 6, 2) or other.dtype != np.bool_:
        raise ValueError("Wrong training fold labels")
    y = np.concatenate((other[1, :1], other[0]), axis=0)
    for t in range(8):
        _equal(other[t], np.delete(y, t, axis=0), "excluded tool")
    return y


def verify(raw, heads, h):
    """Check eight held-tool folds and return only aggregate diagnostics."""
    if h.ndim != 5 or h.shape[:-1] != (8, 6, 2, 2) or h.dtype != np.float32:
        raise ValueError("Expected 192 layer-five endpoints")
    for data in (raw, heads, {"h": h}):
        for k, a in data.items():
            if (
                not isinstance(a, np.ndarray)
                or not a.ndim
                or len(a) != 8
                or not np.isfinite(a).all()
            ):
                raise ValueError("Unusable tensor " + k)
    bits = raw["bits"]
    if bits.shape != (8, len(ARMS), 24) or bits.dtype != np.bool_:
        raise ValueError("Bad forecast shape")
    _equal(bits, raw["scores"] > 0, "thresholds")
    ys = _labels(heads)
    xs = contexts().tolist()
    rows = raw["bank_indices"]
    bank = raw["bank_template"]
    if (
        rows.ndim != 3
        or rows.shape[1] != 3
        or not rows.shape[-1]
        or rows.dtype != np.int64
        or bank.ndim != 3
        or bank.shape[1] != 2
        or bank.dtype != np.float32
        or rows.min() < 0
        or rows.max() >= bank.shape[2]
        or (np.diff(np.sort(rows, axis=-1), axis=-1) == 0).any()
    ):
        raise ValueError("Invalid selection bank")
    errors = defaultdict(float)

    def compare(name, a, b, tol=2e-6):
        errors[name] = max(errors[name], _close(a, b, name, tol))

    def scores(name):
        return raw["scores"][:, ARMS.index(name)]

    gates = {}
    choices = {}
    for name in ("positive", "zero", "edited", "withdrawn", "restored"):
        prior = "active" if name in ("positive", "zero") else name
        prefix = name + "_"
        for t in range(8):
            if name == "zero":
                _equal(
                    raw["zero_choice"][t],
                    raw["positive_choice"][t],
                    "same sparse grouping",
                )
                _equal(raw["zero_pre"][t], raw["positive_pre"][t], "unchanged input")
                _equal(raw["zero_signal"][t], np.zeros((24, 3, 2)), "zero signal")
                _equal(
                    raw["zero_delta"][t],
                    np.zeros((24, 3, rows.shape[-1])),
                    "zero delta",
                )
            else:
                slots, signals, choice, votes = _episode(heads, h, ys, t, prior, xs[t])
                compare("slots", raw[prefix + "slots"][t], slots)
                _equal(raw[prefix + "choice"][t], choice, "choice")
                _equal(raw[prefix + "signal"][t], signals, "signal")
                wanted = np.einsum(
                    "nsd,ndk->nsk",
                    signals.astype(float),
                    bank[t].astype(float)[:, rows[t, choice]].transpose(1, 0, 2),
                )
                compare("shift", raw[prefix + "delta"][t], wanted)
                if name == "positive":
                    for j, arm in enumerate(("vote0", "vote1", "vote")):
                        _equal(scores(arm)[t], votes[:, j], arm)
            compare(
                "bridge",
                raw[prefix + "middle"][t],
                _bridge(raw[prefix + "h6"][t], heads, t),
                1e-5,
            )
            compare(
                "read",
                scores(name)[t],
                raw[prefix + "h13"][t].astype(float) @ heads["read"][t],
                1e-10,
            )
        choices[name] = np.bincount(
            raw[prefix + "choice"].ravel(), minlength=3
        ).tolist()
        gates[name] = _gate(raw[prefix + "pre"], raw[prefix + "delta"])
        compare(
            "softmax",
            raw[prefix + "weights"],
            _weights(raw[prefix + "query"], raw[prefix + "key"]),
            2e-5,
        )
    for field in (
        "pre",
        "delta",
        "choice",
        "signal",
        "h6",
        "middle",
        "query",
        "key",
        "weights",
        "h12",
        "h13",
        "slots",
    ):
        _equal(raw["positive_" + field], raw["restored_" + field], "restored " + field)
    _equal(scores("positive"), scores("restored"), "restored score")
    for control, q, k in (
        ("fixedQ", "zero", "positive"),
        ("fixedK", "positive", "zero"),
        ("fixedBoth", "zero", "zero"),
        ("folded", "positive", "positive"),
    ):
        compare(
            "softmax",
            raw[control + "_weights"],
            _weights(raw[q + "_query"], raw[k + "_key"]),
            2e-5,
        )
    _equal(raw["fixedBoth_weights"], raw["zero_weights"], "both frozen")
    # For any slot with no active change both nonlinear and tangent down
    # projections have exactly the same inputs as the unmodified path.
    z, d = raw["positive_pre"], raw["positive_delta"]
    inert = ((d == 0) | ((z <= 0) & (z + d <= 0))).all(axis=-1)
    for arm in ("positive", "tangent"):
        _equal(raw[arm + "_h6"][inert], raw["zero_h6"][inert], "inert activation")
    virtual = (
        raw["zero_h13"].astype(float)
        + raw["positive_h6"][:, :, 2].astype(float)
        - raw["zero_h6"][:, :, 2].astype(float)
    )
    compare(
        "virtual",
        scores("virtual"),
        np.einsum("tnh,th->tn", virtual, heads["read"]),
        1e-10,
    )
    return {
        "maxErrors": dict(errors),
        "gate": gates,
        "choice": choices,
        "restored": True,
        "inertSlots": int(inert.sum()),
        "trustZero": {
            key: int((heads[key + "_trust"] == 0).sum())
            for key in ("active", "edited", "withdrawn", "restored")
        },
        "changedSelection": {
            key: int((raw[key + "_choice"] != raw["positive_choice"]).sum())
            for key in ("edited", "withdrawn", "restored")
        },
        "tangentH6": _distance(raw["positive_h6"], raw["tangent_h6"]),
        "fixedQ": _distance(raw["positive_weights"], raw["fixedQ_weights"]),
        "fixedK": _distance(raw["positive_weights"], raw["fixedK_weights"]),
        "foldedH12": _distance(raw["positive_h12"], raw["folded_h12"]),
        "foldedMaxError": float(np.abs(scores("positive") - scores("folded")).max()),
        "foldedBitChanges": int(np.sum(bits[:, 0] != bits[:, ARMS.index("folded")])),
    }
