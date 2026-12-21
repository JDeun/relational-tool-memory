"""R6971. Integrate path identification and the conditional decision outcomes."""

import numpy as np
import rtm_repair_anchorway_data as src
import rtm_repair_echo_law as echo

io, PINS = src.io, src.PINS
LOCK = "2acea7db3d9bb39ae04d9504d664641153a8a8febf08f5bd65eaea585b66be2c"
COMMIT = "a70b8d233c39b74a24b4241db7339207c2526f4f"
DEST = src.file(6971, "score")


def integrate(choice, side, law, receipt):
    if (
        choice.shape != (2, 13, 3, 2, 2, 2, 64, 2)
        or not np.isin(choice, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid policy array")
    if receipt.shape != (8, 2, 2, 2) or not (receipt == receipt[:1]).all():
        raise ValueError("Inconsistent path observations")
    # Observed z is the return value, in original convention, of the
    # cached-setting edit or the source-setting edit.
    prob_neg = (receipt[0] < 0) @ np.array([3.0, 4.0]) / 7
    zprob = np.stack([prob_neg, 1 - prob_neg], axis=2)
    np.testing.assert_allclose(
        zprob.mean(1), np.array([[2.0, 5.0], [2.0, 5.0]]) / 7, atol=1e-14, rtol=0
    )
    first = zprob.transpose(0, 2, 1) @ law["mu"] / 2
    by_side = np.stack(
        [first[:, :, (side != k).astype(int)].transpose(0, 2, 1) for k in range(2)],
        axis=1,
    )
    normalized = (choice[:, :, :, :, :, 1] - choice[:, :, :, :, :, 0]).mean(3) / 2
    known = 0.5 + 0.25 * np.einsum("brhstz,pstz->brhpt", normalized, by_side)
    # Each pair contains one eligible cause. The other never changes.
    silent = (1 - prob_neg.max(1)) ** np.array(src.COUNTS)[:, None]
    trial = np.zeros((3, 2, 3))
    trial[:, :, 1] = silent
    trial[:, 0, 2] = 1 - silent[:, 0]
    trial[:, 1, 0] = 1 - silent[:, 1]
    return np.einsum("kph,brhpt->brkpt", trial, known), trial


def screen(rate, pair, passed):
    def margin(rows):
        hit = rows[:, :, 2].mean((2, 3))
        return hit[:, 0] - hit[:, 1:].max(1)

    leave = np.stack([margin(rate[..., (pair != i).all(1)]) for i in range(8)])
    gap = margin(rate)
    mean = rate.mean((3, 4))
    return {
        "mean": mean,
        "gap": gap,
        "leave": leave,
        "gain": mean[:, 0, 2] - mean[:, 0, 0],
        "coding": mean[:, 0, 2] - mean[:, 1, 2],
        "cacheFlip": (rate[:, 0, 2, 0] - rate[:, 2, 2, 0]).mean(-1),
        "unique": (gap >= 0.01 - 1e-12) & (leave.min(0) > 1e-12) & passed,
    }


def report():
    if PINS[6970] != LOCK:
        raise ValueError("Changed forecasts")
    p = io.load(src.file(6970, "policy"), LOCK)
    law = io.load(echo.DEST, PINS[6926])
    data = io.load(src.DEST, PINS[6967])
    pair, side, lang, version = src.keys()
    np.testing.assert_array_equal(pair, data["pair"])
    rate, trial = integrate(p["choice"], side, law, data["pathSign"])
    return {
        "run": 6971,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6967, 6970)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": src.METHODS,
        "counts": src.COUNTS,
        "layout": "Rates by model, method, known-cause pair count, true path (cache/source), ticket. Trial is P(h) by count and true path. Gain over zero pairs, coding over read-only, cacheFlip over same-sign at four pairs on cache path.",
    }, {
        "side": side,
        "lang": lang,
        "version": version,
        "rate": rate,
        "trial": trial,
        **screen(rate, pair, p["passed"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
