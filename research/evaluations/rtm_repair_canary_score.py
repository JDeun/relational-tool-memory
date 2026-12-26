"""R6937. Check requested outcomes conditional on the true cause."""

import numpy as np
import rtm_repair_canary_data as src
import rtm_repair_echo_data as echo

io, PINS = src.io, src.PINS
DEST = src.file(6937, "score")
LOCK = "e189a72342fecbe562f5a165f148c937267729215c3e59c9dab4b247d72939c7"
COMMIT = "67f3a905e941d81b85313e3162b8d93ed2e173b2"


def rates(law, choice, side):
    if (
        choice.shape != (2, 13, 2, 2, 2, 64, 2)
        or not np.isin(choice, [-1, 0, 1]).all()
        or choice[:, 12].any()
    ):
        raise ValueError("Invalid frozen read")
    action = choice.copy()
    result = np.zeros(choice.shape, dtype=float)
    z = law["mass"][:, 2]
    mu = law["mu"]
    for s, o in np.ndindex(2, 2):
        actual = (side != s).astype(int)
        sign = 2 * o - 1
        view = action[:, :, :, s, o]
        view[:, 12] = sign * np.sign((z.T @ mu).T[actual])
        for c in range(2):
            given = view @ z[c]
            result[:, :, :, s, o, :, c] = 0.5 + 0.5 * sign * mu[c, actual] * given
    return result


def screen(rate, pair, passed):
    full = rate.mean((2, 3, 4, 6))

    def margin(x):
        y = x.mean(-1)
        return y[:, 0] - y[:, 1:11].max(-1)

    mean = full.mean(-1)
    gap = margin(full)
    masks = np.stack([(pair != k).all(1) for k in range(8)])
    if not (masks.sum(1) == 48).all():
        raise ValueError("Unbalanced deletion")
    leave = np.stack([margin(full[:, :, m]) for m in masks])
    return {
        "mean": mean,
        "gap": gap,
        "gain": mean[:, 0] - mean[:, 1],
        "receiptGain": mean[:, 0] - mean[:, 11],
        "leave": leave,
        "unique": (gap >= 0.01 - 1e-12) & (leave.min(0) > 1e-12) & passed,
    }


def report():
    if PINS[6936] != LOCK:
        raise ValueError("Wrong forecasts")
    data = io.load(src.DEST, PINS[6933])
    law = io.load(echo.file(6926, "law"), PINS[6926])
    stored = io.load(src.file(6936, "policy"), LOCK)
    pair, side, lang, version = src.keys()
    np.testing.assert_array_equal(data["pair"], pair)
    for key, value in src.report()[1].items():
        np.testing.assert_array_equal(data[key], value)
    rate = rates(law, stored["choice"], side)
    return {
        "run": 6937,
        "registration": src.REG,
        "sources": [PINS[6926], PINS[6933], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": src.METHODS,
        "layout": "Conditional hit by model, reader, order, stronger location and polarity, ticket and actual cause L/E. Signal reversal changes the receipt, holding the latent law fixed.",
    }, {
        "side": side,
        "version": version,
        "lang": lang,
        "rate": rate,
        **screen(rate, pair, stored["passed"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
