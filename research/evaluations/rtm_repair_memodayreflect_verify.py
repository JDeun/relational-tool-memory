"""R9123. Independent primal, intervention, causal bypass and paired score checks."""

import numpy as np
import rtm_repair_memodayreflect_data as data
import rtm_repair_memodayreflect_normal as normal
import rtm_repair_memodayreflect_stats as stats


def readout(x, fit, k):
    loc, sd, w, b = [fit[k + "_" + a] for a in ("loc", "sd", "w", "bias")]
    out = np.empty((64, 4))
    for j in (0, 1):
        out[j::2] = ((x[j::2].astype(float) - loc[j]) / sd[j]) @ w[j] + b[j]
    return out


def validate(rows, train, fit, raw, policy, score):
    normal.check(rows, train, fit)
    eq = np.testing.assert_array_equal
    close = np.testing.assert_allclose
    if train["oldError"].max() > 1e-4 or train["fullError"].any() or raw["check"].any():
        raise ValueError("Layer replay mismatch")
    if (
        raw["error"].shape != (32, 2, 3)
        or raw["error"][..., :2].max() > 1e-3
        or raw["error"][..., 2].any()
    ):
        raise ValueError("Reflection error too large")
    for k in ("loc", "sd", "w", "bias"):
        eq(fit["axis_" + k], train["axis_" + k])
    signs = np.empty((3, 2, 64), int)
    for phase, t, i in np.ndindex(3, 2, 64):
        pair = dict(fit["right"][phase, t, i])
        a, b = fit["left"][t, i]
        if set(pair) != {a, b} or set(pair.values()) != {0, 1}:
            raise ValueError("Invalid experience")
        signs[phase, t, i] = pair[b] - pair[a]
    eq(signs[:, :, ::2], signs[:, :, 1::2])
    eq(signs, policy["direction"])
    eq(signs, raw["direction"])
    eq((signs[0, 0, ::2] != signs[1, 0, ::2]).reshape(2, 16).sum(1), [8, 8])
    x, y = raw["x16"], raw["y17"]
    primary = readout(x, fit, "axis")
    delta = np.empty_like(x, dtype=float)
    for j in (0, 1):
        w = fit["axis_w"][j]
        delta[j::2] = np.outer(
            -2 * primary[j::2].ravel(), fit["axis_sd"][j] * w / (w @ w)
        ).reshape(32, 4, -1)
    z = raw["changed"]
    for t in (0, 1):
        expected = np.where(
            signs[0, t, :, None, None] == 1, x, x + delta.astype(np.float32)
        )
        close(z[t], expected, atol=1e-6, rtol=1e-6)
        close(
            readout(z[t], fit, "axis"),
            signs[0, t, :, None] * primary,
            atol=1e-3,
            rtol=0,
        )
    pos = (signs[0, 0] < 0).astype(int)
    eq(raw["signed"][pos, np.arange(64)], y)
    negative = raw["signed"][1 - pos, np.arange(64)]
    positive = readout(y, fit, "internal")
    negative_score = readout(negative, fit, "internal")
    bypass = readout(y + delta, fit, "internal")
    for phase, t in np.ndindex(3, 2):
        sign = signs[phase, t, :, None]
        expected = np.stack(
            [
                np.where(sign == 1, positive, negative_score),
                positive,
                np.where(
                    sign == 1,
                    readout(y, fit, "bypass"),
                    readout(y + delta, fit, "bypass"),
                ),
                np.where(sign == 1, positive, bypass),
                sign * positive,
                sign * primary,
                sign * readout(x, fit, "f16"),
                sign * readout(y, fit, "f17"),
                sign * readout(np.concatenate((x, y), -1), fit, "joint"),
            ]
        )
        close(policy["scores"][phase, :, t], expected, atol=1e-9, rtol=0)
        eq(policy["pred"][phase, :, t], expected > 0)
    old = raw["general"]
    ok = (
        old.shape == (24, 4)
        and np.all(old[:, :2] == 0)
        and np.all(old[:, 2] == old[:, 3])
    )
    eq(score["general"], ok)
    rng = np.random.default_rng(911701)
    trial = np.stack([rng.permutation(4) for _ in range(64)])
    from rtm_repair_memodayreflect_first import ROWS as first
    from rtm_repair_memodayreflect_second import ROWS as second

    strings = np.array(first + second).reshape(64, 8)
    eq(fit["reports"], strings[np.arange(64)[:, None], 2 + trial])
    eq(fit["questions"], strings[:, 1])
    stats.verify(policy, np.isin(trial, [0, 2]).astype(int), score, ok)
    diff = (negative_score > 0) != (bypass > 0)
    right = trial % 2 == 1
    return {
        "reproduced": np.array(True),
        "general": np.array(ok),
        "residual": np.linalg.norm(negative - y - delta, axis=-1),
        "swaps": np.array(
            [
                np.sum(diff & ((negative_score > 0) == right)),
                np.sum(diff & ((bypass > 0) == right)),
            ]
        ),
        "useful": score["useful"],
        "unique": score["unique"],
    }


def report():
    return {
        "run": 9123,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(9117, 9123)],
        "layout": "Stationary normal equations, sign identity, unbound logits and all paired scores. L2 departure from post-block bypass by report on negative branches. Changed negative decisions won by internal then won by same-reader bypass.",
    }, validate(*(data.read(n) for n in range(9117, 9123)))


if __name__ == "__main__":
    data.io.save(data.file(9123, "verify"), *report())
