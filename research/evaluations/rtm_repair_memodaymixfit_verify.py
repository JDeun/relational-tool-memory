"""R9394. Check train objective, test panel, GPU writes, readouts and all outcomes."""

import numpy as np
import rtm_repair_memodaymixfit_data as m
from rtm_repair_memodayfocuspair_panel import _direction
from rtm_repair_memodayfocuspair_verify import _capture
from rtm_repair_memodaylater_verify import _read
from rtm_repair_memodaymixfit_audit import check
from rtm_repair_memodaymixfit_certificate import certify
from rtm_repair_memodaymixfit_garden import ROWS as garden
from rtm_repair_memodaymixfit_studio import ROWS as studio

eq = np.testing.assert_array_equal


def panel(bank):
    rows = np.asarray(garden + studio)
    texts = set(rows.flat)
    eq(len(texts), 192)
    for prior in (
        m.pair.focus.read(9267),
        m.pair.transfer.fresh.read(9316),
        m.pair.transfer.read(9323),
        m.pair.read(9365),
    ):
        for k, v in prior.items():
            if k.endswith(("questions", "reports")) and texts.intersection(v.flat):
                raise ValueError("Reused text")
    for q in (0, 1):
        slots = 4 * np.arange(16)[:, None] + 2 * q + np.arange(2)
        eq(bank["questions"][slots], rows[..., q])
        eq(bank["reports"][slots], rows[..., 2:])
    return _direction(bank, 938602)


def endpoints(raw, z, err):
    a = raw["combined"]
    eq(a.shape, (2, 9, *z.shape[1:]))
    eq(a.dtype, np.float32)
    return (
        max(np.max(abs(a[:, 8] - z[0])), np.max(abs(a[:, 0] - z[1])), np.max(abs(err)))
        <= 1e-4
    )


def audit_readers(raw, heads, old, scores):
    def ends(weights, head, source):
        return np.stack([_read(weights, head, x) for x in raw[source]])

    x = ends(heads, "avgX", "x")
    z = ends(heads, "avgZ", "z")
    hz = ends(heads, "inside", "z")
    legacy = [
        ends(old, k, key)
        for k, key in (("direct", "x"), ("post", "z"), ("shared", "z"))
    ]
    off = _read(old, "shared", raw["off"])
    erased = _read(heads, "inside", raw["off"])
    for side, k in np.ndindex(2, 5):
        j = 4 - k if side else 4 + k
        h, d = raw["combined"][:, j]

        def average(a, j=j):
            return (j * a[0] + (8 - j) * a[1]) / 8

        expected = np.stack(
            [
                _read(heads, "inside", h),
                average(x),
                average(z),
                _read(heads, "avgProduct", d),
                average(hz),
                _read(heads, "avgZ", h),
                _read(old, "shared", h),
                average(legacy[2]),
                *(a[side] for a in legacy),
                off,
                erased,
            ]
        ).reshape(13, 16, 16)
        np.testing.assert_allclose(
            scores[:, side, k], expected, rtol=0, atol=1e-9, equal_nan=False
        )
        eq(scores[:, side, k] > 0, expected > 0)


def report():
    bank = m.read(9386)
    direction = panel(bank)
    train_index = m.pair.focus.read(9267)["train_index"]
    saved = m.read(9389)
    policy = m.read(9392)
    result = m.read(9393)
    check(bank, m.evidence(), m.log.read(9361)["truth"], policy, result)
    gradient = []
    for i, key in enumerate("qg"):
        h = {k[2:]: v for k, v in saved.items() if k.startswith(key + "_")}
        training = m.pair.transfer.fresh.training(key)
        original = m.read(9387 + i)
        if not endpoints(original, training["z"], original["error"]):
            raise ValueError("Invalid layer replay during training")
        gradient.append(certify(training, original["combined"], h, train_index))
        raw = m.read(9390 + i)
        valid = _capture(raw, bank["index"], direction, (1024, 1536)[i])
        hook = raw["intervention"]
        eq(hook.shape, (9, 3))
        valid = valid and (hook[:, 1] == 0).all() and endpoints(raw, raw["z"], hook)
        for item in ("general", "unbound"):
            a = raw[item]
            eq(a.shape, (24, 3))
            valid = valid and (a[:, 0] == 0).all() and np.array_equal(a[:, 1], a[:, 2])
        audit_readers(raw, h, m.pair.transfer.fresh.old(key), policy["scores"][i])

        def win(j, limit=8, i=i):
            return result["gain"][i, j] >= limit and result["ci"][i, j, 0] > 0

        improve = valid and win(6) and win(12, 24)
        superior = improve and all(win(j) for j in [1, 2, 3, 4, 7, 8, 9, 10])
        eq(
            [
                result[k][i]
                for k in ("stable", "improve", "inference", "training", "superior")
            ],
            [valid, improve, valid and win(4), valid and win(13), superior],
        )
    return {
        "run": 9394,
        "registration": m.REG,
        "sources": [
            m.PINS[n]
            for n in (
                9267,
                9268,
                9269,
                9310,
                9311,
                9316,
                9323,
                9361,
                9363,
                9365,
                *range(9386, 9394),
            )
        ],
        "layout": "Primal equations, frozen readers and all contrasts independently reconstructed.",
    }, {"reproduced": np.asarray(True), "certified": np.asarray(gradient) <= 1e-7}


if __name__ == "__main__":
    m.io.save(m.file(9394, "verify"), *report())
