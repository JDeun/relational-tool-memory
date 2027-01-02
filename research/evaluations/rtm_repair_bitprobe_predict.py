"""R6716. Buy one of two diagnostic questions after the current decision."""

import numpy as np
import rtm_repair_bitprobe_stream as src

io = src.io
PINS = src.PINS
DEST = src.file(6716, "predict")
START = np.array([0.90, 0.025, 0.05, 0.025])
RULES = ("direction", "bin", "DDBB", "simple", "information")
TOL = 1.0e-14


def inputs():
    table = src.old.load(6701, "nextcheck-bank")
    x = table["channel"]
    m = src.old.load(6441, "source-mass")["mass"]
    high = (m[:, abs(x) >= 0.6].sum(-1) / m.sum(-1)).mean()
    return {"channel": x, "q": table["q"], "high": high}


def observer(bits, selected):
    if bits.shape[1:] != (*selected.shape, 2) or bits.dtype.kind != "b":
        raise ValueError("Invalid response table")
    last = -1

    def purchase(t, ask):
        nonlocal last
        if (
            t != last + 1
            or t >= selected.shape[-1]
            or ask.shape != (5, len(bits), *selected.shape[:-1])
            or ask.dtype.kind != "i"
            or not np.isin(ask, [-1, 0, 1]).all()
            or ((ask < 0) != (selected[..., t] < 0)).any()
        ):
            raise ValueError("Invalid purchase")
        last = t
        values = bits[..., t, :]
        reply = np.take_along_axis(values[None], ask.clip(0)[..., None], -1)[..., 0]
        return np.where(ask < 0, -1, reply).astype(np.int8)

    return purchase


def entropy(p):
    return -p * np.log(p) - (1 - p) * np.log1p(-p)


def information(p, likelihood):
    return entropy((p * likelihood).sum(-1)) - (p * entropy(likelihood)).sum(-1)


def predict(data, observed, ticket, selected, scenarios, purchase):
    x = data["channel"]
    q = data["q"]
    rate = float(data["high"])
    if (
        ticket.shape != selected.shape
        or ticket.ndim != 3
        or observed.shape != (*ticket.shape, 2)
        or scenarios < 1
        or q.shape != (2, 48)
        or not 0 <= rate <= 1
        or not np.isfinite(x).all()
        or not np.isfinite(q).all()
        or (q < 0).any()
        or (q > 1).any()
        or not np.isin(selected, [-1, 0, 1]).all()
        or (ticket < 0).any()
        or (ticket >= 48).any()
        or (observed < 0).any()
        or (observed >= len(x)).any()
    ):
        raise ValueError("Invalid visible inputs")
    shape = (5, scenarios, *ticket.shape)
    prob = np.empty((*shape, 4))
    ask = np.empty(shape, dtype=np.int8)
    reply = np.empty_like(ask)
    action = np.empty((2, *shape), dtype=np.int8)
    p = np.broadcast_to(START, (*shape[:-1], 4))
    count = np.zeros(ticket.shape[:-1], int)
    for t in range(ticket.shape[-1]):
        prob[..., t, :] = p
        records = x[observed[..., t, :]]
        d = np.sign(records[..., 0]) != np.sign(records[..., 1])
        high = abs(records) >= 0.6
        b = high[..., 0] != high[..., 1]
        a = p[..., 0] + p[..., 3] * (1 - 2 * d)
        r = a[..., None] * records + p[..., 1:2] * records[..., ::-1]
        weight = q[:, ticket[..., t]][:, None, None]
        action[..., t] = np.sign(weight * r[..., 0] - (1 - weight) * r[..., 1])
        sel = selected[..., t]
        u = np.where(np.where(sel == 0, high[..., 0], high[..., 1]), 1 - rate, rate)
        direction = np.full((*d.shape, 4), 0.03)
        direction[..., 1] = direction[..., 3] = 0.03 + 0.94 * d
        direction[..., 2] = 0.5
        magnitude = np.full_like(direction, 0.03)
        magnitude[..., 1] = 0.03 + 0.94 * b
        magnitude[..., 2] = 0.03 + 0.94 * u
        delta = information(p, magnitude) - information(p, direction)
        choose = delta > TOL
        choose[0] = False
        choose[1] = True
        choose[2] = count % 4 >= 2
        choose[3] = ~d & b
        which = np.where(sel < 0, -1, choose).astype(np.int8)
        bit = purchase(t, which.copy())
        if (
            bit.shape != which.shape
            or bit.dtype.kind != "i"
            or not np.isin(bit, [-1, 0, 1]).all()
            or ((bit < 0) != (which < 0)).any()
        ):
            raise ValueError("Invalid reply")
        ask[..., t] = which
        reply[..., t] = bit
        likelihood = np.where(choose[..., None], magnitude, direction)
        update = p * np.where(
            bit[..., None] < 0,
            1.0,
            np.where(bit[..., None] == 1, likelihood, 1 - likelihood),
        )
        p = (95 * update / update.sum(-1, keepdims=True) + START) / 96
        count += sel >= 0
    return {"prob": prob, "action": action, "ask": ask, "reply": reply}


def report():
    w = io.load(src.DEST, PINS[6715])
    data = inputs()
    run = predict(
        data,
        w["observed"],
        w["ticket"],
        w["selected"],
        5,
        observer(w["bits"], w["selected"]),
    )
    return {
        "run": 6716,
        "registration": src.REG,
        "rules": RULES,
        "high": float(data["high"]),
        "sources": [PINS[k] for k in (6441, 6701, 6715)],
        "layout": "All rules compute both information scores in nats. Ties within 1e-14 favor direction. Rule, scenario, group, path, time. Probabilities before each purchase in order normal, swap, replacement and sign exchange. Actions prepend frozen reader.",
    }, run


if __name__ == "__main__":
    io.save(DEST, *report())
