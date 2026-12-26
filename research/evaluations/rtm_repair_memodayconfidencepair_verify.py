"""R9370. Reconstruct each affine score and independently audit paired results."""

import numpy as np
import rtm_repair_memodayconfidencelog_fit as log
import rtm_repair_memodayconfidencepair_data as m
from rtm_repair_memodayconfidencepair_aquarium import ROWS as aquarium
from rtm_repair_memodayconfidencepair_audit import check
from rtm_repair_memodayconfidencepair_printshop import ROWS as shop
from rtm_repair_memodayfocuspair_panel import _direction
from rtm_repair_memodayfocuspair_verify import _capture, _features
from rtm_repair_memodaylater_verify import _read

eq = np.testing.assert_array_equal


def panel(bank):
    rows = np.asarray(aquarium + shop)
    texts = set(rows.flat)
    if (
        rows.shape != (16, 2, 6)
        or len(texts) != 192
        or not all(t.strip() for t in texts)
    ):
        raise ValueError("Malformed or repeated text")
    for prior in (
        m.focus.read(9267),
        m.transfer.fresh.read(9316),
        m.transfer.read(9323),
    ):
        if any(
            texts.intersection(a.flat)
            for k, a in prior.items()
            if k.endswith(("questions", "reports"))
        ):
            raise ValueError("Reused question or report")
    for q in (0, 1):
        slots = 4 * np.arange(16)[:, None] + 2 * q + np.arange(2)
        eq(bank["questions"][slots], rows[..., q])
        eq(bank["reports"][slots], rows[..., 2:])
    return _direction(bank, 936502)


def inspect(raw, heads, scores, bank, signs, width):
    ok = _capture(raw, bank["index"], signs, width)
    combined = raw["combined"]
    eq(combined.shape, (2, 9, 64, 4, width))
    eq(combined.dtype, np.float32)
    test = raw["intervention"]
    eq(test.shape, (9, 3))
    for k in ("general", "unbound"):
        a = raw[k]
        eq(a.shape, (24, 3))
        ok = ok and (a[:, 0] == 0).all() and (a[:, 1] == a[:, 2]).all()
    ok = ok and (test[:, 1] == 0).all() and np.max(abs(test)) <= 1e-4
    for j, side in [(0, 1), (8, 0)]:
        ok = ok and np.max(abs(combined[:, j] - raw["z"][side])) <= 1e-4
    base = {k: np.array([_read(heads, k, v) for v in a]) for k, a in _features(raw)}
    base["hz"] = np.array([_read(heads, "shared", v) for v in raw["z"]])
    off = _read(heads, "shared", raw["off"])
    for side, level in np.ndindex(2, 5):
        weight = 4 + level
        step = weight if side == 0 else 8 - weight

        def blend(key, weight=weight, side=side):
            pair = base[key]
            return (weight * pair[side] + (8 - weight) * pair[1 - side]) / 8

        h, d = [_read(heads, "shared", a[step]) for a in combined]
        ref = np.stack(
            [
                h,
                off,
                base["shared"][side],
                base["direct"][side],
                base["post"][side],
                base["hz"][side],
                blend("direct"),
                blend("post"),
                blend("hz"),
                d,
                blend("shared"),
                h,
                base["concat"][side],
                base["postConcat"][side],
            ]
        ).reshape(14, 16, 16)
        out = scores[:, side, level]
        np.testing.assert_allclose(out, ref, rtol=0, atol=1e-9, equal_nan=False)
        eq(out > 0, ref > 0)
    return ok


def report():
    bank, policy, score = [m.read(n) for n in (9365, 9368, 9369)]
    signs = panel(bank)
    check(bank, log.read(9363), log.read(9361)["truth"], policy, score)
    for i, key in enumerate("qg"):
        ok = inspect(
            m.read(9366 + i),
            m.transfer.fresh.old(key),
            policy["scores"][i],
            bank,
            signs,
            (1024, 1536)[i],
        )
        low = score["ci"][i, :, 0]

        def win(j, margin, i=i, low=low):
            return score["gain"][i, j] >= margin and low[j] > 0

        replace = ok and win(2, 8) and win(1, 24) and low[5] >= -4
        superior = replace and all(win(j, 8) for j in [3, 4, 5, 6, 7, 8, 9, 10, 12, 13])
        eq(
            [score[k][i] for k in ("stable", "replace", "allocation", "superior")],
            [ok, replace, ok and win(11, 1), superior],
        )
    return {
        "run": 9370,
        "registration": m.REG,
        "sources": [
            m.PINS[n]
            for n in (9267, 9269, 9311, 9316, 9323, 9361, 9363, *range(9365, 9370))
        ],
        "layout": "Independent text, hook, reader, correction, count, interval and decision checks.",
    }, {"reproduced": np.asarray(True)}


if __name__ == "__main__":
    m.io.save(m.file(9370, "verify"), *report())
