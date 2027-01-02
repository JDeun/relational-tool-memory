"""R6931. Evaluate frozen one-probe mixtures for every true switch time."""

import numpy as np
import rtm_repair_echo_data as old
import rtm_repair_echotime_policy as src

io, PINS = src.io, src.PINS
DEST = src.file(6931, "score")
LOCK = "b0b902809cc5145f5bee9aa4c15b8d05496a7cec2417314607c56c158b1fa5c4"
COMMIT = "f1a18ef891cb5879eb24182b1449eabc88888289"


def rates(plan, law, side):
    tensor = src.coefficients(law)
    hit = 0.5 + np.einsum("nmatz,jatzr->nmrj", plan["signed"], tensor) / 16
    # Lookup by probability first, then grade only the requested side.
    weak = (np.arange(2)[:, None, None] != side[None, None, :]).astype(int)
    return hit[plan["index"], :, weak, :]


def screen(rate, pair):
    if rate.shape != (2, 5, 2, 2, 2, 64, 4, 8) or not np.isfinite(rate).all():
        raise ValueError("Unexpected time panel")
    by_request = rate.mean(axis=(2, 3, 4))
    mean = by_request.mean(2)
    worst = mean.min(-1)

    def gap(mask):
        scores = by_request[:, :, mask].mean(2).min(-1)
        return scores[:, 0, 3] - scores[:, 1:].max(axis=(1, 2))

    lead = gap(np.ones(64, dtype=bool))
    leave = np.stack([gap((pair != k).all(-1)) for k in range(8)])
    return {
        "mean": mean,
        "worst": worst,
        "gap": lead,
        "leave": leave,
        "improve": worst[:, 0, 3] - worst[:, 0, 0],
        "timing": worst[:, 0, 3] - worst[:, 0, 2],
        "stableLoss": mean[:, 0, 0, -1] - mean[:, 0, 3, -1],
        "unique": (lead >= 0.01 - 1e-12) & (leave.min(0) > 1e-12),
    }


def report():
    if PINS[6930] != LOCK:
        raise ValueError("Wrong policy")
    data = io.load(old.previous.DEST, PINS[6919])
    side = io.load(old.file(6928, "score"), PINS[6928])["side"]
    law = io.load(old.file(6926, "law"), PINS[6926])
    plan = io.load(src.DEST, LOCK)
    rate = rates(plan, law, side)
    t = np.array([x[0] for x in src.ACTIONS])
    schedule = plan["mass"][plan["index"]].mean((2, 3, 4, 5))
    summary = np.stack([schedule[..., t == i].sum(-1) for i in range(8)], -1)
    return {
        "run": 6931,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6919, 6926, 6928, 6930)],
        "methods": src.METHODS,
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Rate by backbone, reader, display, strong side, polarity, ticket, timing rule and change boundary (last is stable). Take minimum after averaging contexts. Schedule uses the same weights as the score.",
    }, {
        "side": side,
        "rate": rate,
        "schedule": schedule,
        "time": summary,
        **screen(rate, data["pair"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
