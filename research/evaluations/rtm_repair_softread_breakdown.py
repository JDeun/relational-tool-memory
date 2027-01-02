"""Exploratory breakdown for R7265. True error states are for scoring only."""

import numpy as np
import rtm_repair_softread_score as s

p = s.p


def decompose(initial, final, weight, diff):
    if (
        not np.isfinite(diff).all()
        or not (np.abs(diff) <= 1).all()
        or initial.dtype.kind != "b"
        or final.dtype.kind != "b"
        or not (weight >= 0).all()
        or abs(np.broadcast_to(weight, diff.shape).sum() - 1) > 1e-12
    ):
        raise ValueError("Invalid state flags, score changes or weights")
    cells = initial.astype(int) * 2 + final
    parts = []
    for k in range(4):
        w = weight * (cells == k)
        parts.append(
            [
                np.broadcast_to(w, diff.shape).sum(),
                (w * diff.clip(min=0)).sum(),
                (w * (-diff).clip(min=0)).sum(),
            ]
        )
    return np.array(parts)


def report():
    indices, f, mass = s.inputs()
    w = p.dev.probabilities(mass)[..., None] / 128
    start = (np.arange(4) != 0)[None, :, None, None, None, None]
    rows = []
    for n, index, model in zip(p.PANELS, indices, f["votes"], strict=True):
        if n == 7225:
            state = p.io.load(p.last.DEST, p.PINS[7231])["stopState"]
        else:
            stop = p.dev.first if n == 7186 else p.dev.second
            state = p.io.load(stop.DEST, p.PINS[n + 9])["state"]
        slots = index[:, :2] @ [2, 1]
        end = state[..., 1, slots] != 0
        delta = (0.5 - index[:, 2]) * (model[..., 0] - model[..., 4])
        rows.append([decompose(start, end, w, x) for x in delta])
    by_panel = np.stack(rows)
    group = p.io.load(s.DEST, s.PINS[7265])["group"].reshape(3, 8, 2, 310).mean(1)
    change = by_panel[..., 1] - by_panel[..., 2]
    np.testing.assert_allclose(
        change.sum(-1), group[..., 0] - group[..., 4], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(by_panel[..., 0].sum(-1), 1, rtol=0, atol=1e-12)
    return by_panel


if __name__ == "__main__":
    x = report()
    np.set_printoptions(precision=6, suppress=True)
    print(
        "Order CC, CE, EC, EE where E means at least one wrong label. Mass %, gain, loss, net in percentage points."
    )
    print("Models Qwen, Gemma")
    y = x.mean(0) * 100
    print(np.concatenate([y, (y[..., 1] - y[..., 2])[..., None]], -1))
    print("By panel, net contribution by state (pp)")
    print((x[..., 1] - x[..., 2]) * 100)
