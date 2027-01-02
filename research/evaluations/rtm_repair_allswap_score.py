"""R6748/51. Every ordered, parity-matched exchange at fixed recipient utility."""

import numpy as np
import rtm_repair_crossbody_score as previous

data = previous.data
io, PINS = previous.io, previous.PINS
REG = "14d319ef55434db3dc024b3ea1f5923327b56e7c"
METRICS = ("own", "swapped", "gain", "textFlip")
GATES = ("ridge", "lexical", "raw", "on", "off")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-allswap-{label}.json"


def table(sign, masks, edge):
    styles = sign.shape[2]
    gates = 4 if styles == 4 else 5
    if (
        styles not in (4, 8)
        or sign.shape != (2, 7, styles, 2, 48, 4, 2, 16)
        or not np.isin(sign, (-1, 0, 1)).all()
        or masks.shape != (gates, styles, 2, 48)
        or masks.dtype.kind != "b"
        or not masks[-2].all()
        or masks[-1].any()
        or edge.shape != (48, 4, 2, 16)
        or not np.isfinite(edge).all()
        or abs(edge).max() > 1 + 1e-12
    ):
        raise ValueError("Invalid policy, actions or recipient outcomes")
    # Each of the 4 strata (population x parity) contains 8 paths.
    order = np.arange(16).reshape(8, 2).T
    weights = edge.transpose(1, 2, 3, 0)[:, :, order, :]
    out = []
    for mask in masks:
        selected = np.where(mask[..., None, None, None], sign, sign[:, :1])

        def activity(role, selected=selected):
            block = selected[:, :, :, role].transpose(0, 1, 4, 5, 6, 2, 3)
            return block[:, :, :, :, order, :, :]

        action = activity(0).mean(-2)
        # The receiver chooses the outcome law, the donor supplies the action.
        rate = 0.61375 + 0.21375 * np.matmul(weights, action.swapaxes(-2, -1)) / 48
        own = np.broadcast_to(
            np.diagonal(rate, axis1=-2, axis2=-1)[..., None], rate.shape
        )
        literal = activity(1).reshape(2, 7, 4, 2, 2, 8, styles * 48)
        change = (literal[..., None, :, :] != literal[..., :, None, :]).mean(-1)
        out.append(np.stack([own, rate, own - rate, change], -1))
    return np.stack(out, 1)


def report(held=False):
    edge = previous.targets(io.load(data.DEST, PINS[6672]))[0]
    rows = []
    if held:
        import rtm_repair_gatehold_data as fresh

        ref = io.load(fresh.file(6741, "freeze"), PINS[6741])
        for s, m in zip(ref["sign"], ref["active"], strict=True):
            rows.append(table(s, m, edge))
        n, ids, gates = 6751, (6596, 6598, 6672, 6741), GATES
    else:
        z = io.load(previous.policy.DEST, PINS[6677])
        for j, name in enumerate(data.NAMES):
            a = io.load(data.file(6675 + j, "apply-" + name), PINS[6675 + j])
            signs = np.sign(a["margin"][:, :, 14:18]).astype(np.int8)
            rows.append(table(signs, z["active"][j, :, 14:18], edge))
        n, ids, gates = (
            6748,
            (6596, 6598, 6672, 6675, 6676, 6677),
            previous.policy.GATES,
        )
    return {
        "run": n,
        "registration": REG,
        "sources": [PINS[i] for i in ids],
        "heads": previous.policy.HEADS,
        "gates": gates,
        "metrics": METRICS,
        "layout": "Model, seed, gate, reader, condition, population, parity, recipient, donor, metric. Local index i is original path 2*i+parity. Both axes include the same-history diagonal for audit. Equal means over tickets and styles. Ties receive half credit for recovery, and count as a separate text action.",
    }, {"table": np.stack(rows)}


if __name__ == "__main__":
    io.save(file(6748, "score"), *report())
