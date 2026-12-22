"""R7606. Keep the choice of a repeat separate from its verified return."""

import numpy as np
import rtm_repair_memofit_score as fit
import rtm_repair_memorevisit_policy as p
from rtm_repair_memobind_score import holm

io, PINS = p.io, p.PINS
DEST = p.file(7606, "score")
LOCK = "ba2f970feeebf08af7ba1ed9ef7fd9f7dc199471c0569e0124421a5fc7980410"
COMMIT = "0b11df1c03cd2baed72c0f5879f2744cde185f58"
UNIT = 2 * fit.DEN


def read(actions, choice, method):
    return np.take_along_axis(actions[..., method], choice.T[None, :, None, :], -1)


def contingent(z, a, b, t):
    # These counts and the original records are all the selector observes.
    pr = z["pick"][:, :, a, b].swapaxes(0, 1)[None, :, None]
    current = z["actions"][:, :, :, a, b]
    old = z["gate"][:, :, a, b]
    no_call = read(current, old, 0)
    no_full = read(current, old, 5)
    result = np.zeros((*no_call.shape, 16), np.int8)
    for source, (i, j) in enumerate(((t, b), (a, t))):
        prob = pr if source == 0 else 2 - pr
        repeat = z["actions"][:, :, :, i, j]
        verified = z["after"][:, :, i, j, source]
        fresh = read(repeat, verified, 0)
        unchanged = read(repeat, z["gate"][:, :, i, j], 0)
        solo = np.broadcast_to(repeat[..., 3 + source, 0, None], fresh.shape)
        cos = np.broadcast_to(
            z["weighted"][:, :, i, j, source].T[None, :, None, :], fresh.shape
        )
        other = np.stack(
            [
                solo,
                unchanged,
                *[read(repeat, verified, k) for k in (1, 2, 3, 4)],
                cos,
                no_call,
                read(repeat, verified, 5),
                no_full,
            ],
            -1,
        )
        result[..., :6] += prob * fresh[..., None]
        result[..., 6:] += prob[..., :1] * other
    return result


def integrate(z):
    w = fit.weights()
    total = np.zeros((2, 32, 8, 2, 16), np.int64)
    conflict = np.zeros_like(total)
    found = np.zeros((2, 6), np.int64)
    for a, b, t in np.ndindex(2, 2, 2):
        mass = w[:, a ^ t, b ^ t]
        credit = 2 + (1 - 2 * t) * contingent(z, a, b, t)
        part = np.einsum("mijhk,sh->mijsk", credit, mass)
        total += part
        if a != b:
            conflict += part
            pick = z["pick"][:, :, a, b].astype(np.int64)
            found += mass @ (pick if a != t else 2 - pick).sum(1)
    return total, conflict, found / (32 * (fit.DEN // 100) * 33)


def compare(total):
    mixed = 3 * total[..., 0, :] + total[..., 1, :]
    diff = mixed[..., :1] - mixed[..., 1:14]
    lang = diff.reshape(2, 32, 2, 4, 13).sum((1, 3))
    style = diff.reshape(2, 2, 16, 8, 13).sum((1, 3))
    signs = 1 - 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1)
    null = signs @ style.transpose(1, 0, 2).reshape(16, 26)
    raw = (abs(null) >= abs(style.sum(1)).reshape(1, 26)).mean(0).reshape(2, 13)
    adj = holm(raw)
    unit = 4 * 256 * UNIT
    cut = (unit // 200) * np.array([1] * 7 + [4] * 5 + [2])
    safe = (total[..., 1, 0] - total[..., 1, 13]).sum((1, 2)) >= -(unit // 800)
    preserve = (mixed[..., 14] - mixed[..., 15]).sum((1, 2)) >= -(unit // 200)
    passed = (
        (lang > 0).all(1)
        & (adj <= 0.05)
        & (style.sum(1) >= cut)
        & (safe & preserve)[:, None]
    )
    return {
        "language": lang / (unit // 2),
        "p": raw,
        "adjusted": adj,
        "safe": safe,
        "preserve": preserve,
        "passed": passed,
    }


def evaluate(z):
    if (
        not np.array_equal(z["rates"], p.prior.RATES)
        or not np.array_equal(z["methods"], p.METHODS)
        or not np.array_equal(z["groups"], np.arange(32).reshape(4, 8).T)
        or z["pick"].shape != (81, 32, 2, 2, 6)
        or not np.isin(z["pick"], (0, 1, 2)).all()
        or not np.isin(z["actions"], (-1, 0, 1)).all()
        or not np.isin(z["after"], [1, 2, 3, 4]).all()
    ):
        raise ValueError("Unexpected repeat plan")
    total, bad, found = integrate(z)
    expected = total.sum((1, 2)) / (256 * UNIT)
    folds = np.stack(
        [np.delete(total, g, axis=1).sum((1, 2)) / (28 * 8 * UNIT) for g in z["groups"]]
    )
    np.testing.assert_allclose(folds.mean(0), expected, atol=1e-12, rtol=0)
    conflict = bad.sum((1, 2)) / (256 * (UNIT // 100) * 33)
    return dict(
        expected=expected,
        conflict=conflict,
        found=found,
        folds=folds,
        mix=(3 * expected[:, 0] + expected[:, 1]) / 4,
        **compare(total),
    )


def report():
    if LOCK != PINS[7605]:
        raise ValueError("Changed repeat plan")
    result = evaluate(io.load(p.DEST, LOCK))
    ref = io.load(fit.DEST, PINS[7600])
    np.testing.assert_allclose(
        result["expected"][..., [13, 15]],
        ref["expected"][..., [0, 12]],
        atol=1e-12,
        rtol=0,
    )
    return {
        "run": 7606,
        "registration": p.REG,
        "sources": [PINS[7600], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model by stable or reversed, sixteen policies. Found is conditional on exactly one error, by regime and the six ways to allocate one additional call.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
