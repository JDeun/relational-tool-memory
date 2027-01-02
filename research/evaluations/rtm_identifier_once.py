"""R5863. Lock one randomly selected direct read per request, no averaging of the two answers."""

import numpy as np
import rtm_identifier_plan as first

io = first.io
data = first.data
pred = first.pred
REG = "ffcba0dc2fd7b02644184bf6b9404ad7e025a1c4"
PLAN = "71d15362b92998a3f947dad0645a41280d710f5da81082db19794bac94ad7489"
DEST = data.file(5863, "plan")


def draws():
    a = np.random.default_rng(586301).integers(0, 2, size=(16, 112))
    return np.concatenate((a, 1 - a))


def select(logits, lengths, display, choice):
    # Address only the requested rows, including in development.
    idx = np.argsort(display)[2 * np.arange(112) + choice]
    pair = logits[idx].astype(float)
    gap = pair[:, 0] - pair[:, 1]
    if not np.isfinite(gap).all():
        raise ValueError("Invalid observation")
    means = np.array([gap[:64][np.arange(64) // 4 != i].mean() for i in range(16)])
    bias = gap[:64].mean()
    score = (gap - np.r_[np.repeat(means, 4), np.full(48, bias)]) * (1.0 - 2.0 * choice)
    scale, loss = pred.cal.calibrate(
        np.stack([score[:64], -score[:64]], axis=1), pred.Y
    )
    p = pred.cal.sigmoid(scale * score[64:])
    return {
        "index": idx,
        "score": score,
        "bias": bias,
        "scale": scale,
        "cv": loss,
        "tokens": lengths[idx],
        "prob": np.stack([p, 1 - p]),
    }


def report():
    first_plan = io.load(first.DEST, PLAN)
    coin = draws()
    rng = np.random.default_rng(586303)
    common = np.stack([rng.permutation(48) < 12 for _ in coin])
    store = []
    for i in range(2):
        _, v = first.load(i)
        block = [
            select(
                v["direct_logits"], v["direct_lengths"], data.old.orders()[1], choice
            )
            for choice in coin
        ]
        raw = {k: np.stack([x[k] for x in block]) for k in block[0]}
        raw["internalTokens"] = len(v["tokens"]) + len(v["record_tokens"])
        raw["allDirectTokens"] = len(v["direct_tokens"])
        np.testing.assert_array_equal(
            raw["tokens"].sum(1)[:16] + raw["tokens"].sum(1)[16:],
            raw["allDirectTokens"],
        )
        raw["prob"] = np.stack(
            (np.broadcast_to(first_plan["prob"][i, 0], raw["prob"].shape), raw["prob"]),
            axis=1,
        )
        schedules = pred.policy.plan(raw["prob"])
        np.testing.assert_array_equal(
            schedules["mask"][:, 0],
            np.broadcast_to(first_plan["mask"][i, 0], schedules["mask"][:, 0].shape),
        )
        raw["mask"] = np.stack(
            [
                schedules["mask"],
                np.broadcast_to(common[:, None, None, :], raw["prob"].shape),
            ]
        )
        store.append(raw)
    arrays = {k: np.stack([x[k] for x in store]) for k in store[0]}
    arrays["coin"] = coin
    return {
        "run": 5863,
        "registration": REG,
        "original": PLAN,
        "sources": first.LOCKS,
        "axes": "prob: model,draw,arm [RTM,single],observed direction,item; mask inserts schedule [own,common] after model. tokens and index include development first.",
    }, arrays


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
