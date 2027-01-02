"""R6958. Average over every possible prior history for seven unseen switch levels."""

from math import comb

import numpy as np
import rtm_repair_agepairs_policy as src
import rtm_repair_echo_data as echo

io, PINS = src.io, src.PINS
LOCK = "f1ddf1abc2bc8dc6d87afe374b22c58f1133790847f902fbdc1c21ab2d20e743"
COMMIT = "1150028ad92b90e88aa08ed521d636ff30798ded"
DEST = src.file(6958, "score")
RULES = ("stable", "neutral", "pairs4", "pairs32", "given_s")


def weights(k, counts, grid):
    s = grid[k]
    sizes = counts.sum(1)
    multiplicity = np.asarray(
        [
            comb(int(n), int(a)) * comb(int(n - a), int(b))
            for n, (a, b, _) in zip(sizes, counts, strict=True)
        ]
    )
    prob = (src.pattern(s) ** counts).prod(1) * multiplicity
    weights = np.zeros((5, len(counts) + len(grid)))
    weights[0, len(counts)] = 1
    weights[1, 0] = 1
    for row, m in enumerate(src.SIZES[1:], 2):
        weights[row, : len(counts)] = np.where(sizes == m, prob, 0)
    weights[4, len(counts) + k] = 1
    np.testing.assert_allclose(weights.sum(1), 1, atol=1e-13, rtol=0)
    return weights


def integrate(policy, side, law):
    counts, grid = policy["counts"], policy["switch"]
    np.testing.assert_array_equal(counts, src.histories())
    np.testing.assert_array_equal(grid, src.SWITCH)
    choices = policy["choice"]
    if (
        choices.shape != (2, 6, 584, 2, 2, 2, 64, 2)
        or not np.isin(choices, [-1, 0, 1]).all()
    ):
        raise ValueError("Unexpected choice panel")
    # Collapse display order and normalize the observed strong polarity.
    choice = (choices[:, :, :, :, :, 1].astype(float) - choices[:, :, :, :, :, 0]).mean(
        3
    ) / 2
    out = []
    diagnostics = []
    for k, s in enumerate(grid):
        w = weights(k, counts, grid)
        forecast = np.einsum("ph,brhstz->brpstz", w, choice, optimize=True)
        # Two rows for the old sign, two columns for the requested role.
        joint = law["mass"][:, 2].T @ ((1 - s) * law["mu"] + s * law["mu"][::-1]) / 2
        directions = np.stack([joint[:, (side != i).astype(int)].T for i in range(2)])
        out.append(0.5 + 0.25 * (forecast * directions).sum(axis=(3, 5)))
        diagnostics.append(
            np.stack(
                [w @ policy["estimate"], w @ np.square(policy["estimate"] - s)], axis=1
            )
        )
    return np.stack(out, axis=2), np.stack(diagnostics)


def screen(rate, pair):
    mean = rate.mean(-1)

    def margin(tickets):
        avg = tickets.mean((2, 4))
        reference = np.delete(avg[:, :, [0, 1, 3]].reshape(2, -1), 2, axis=1)
        return avg[:, 0, 3] - reference.max(-1)

    gap = margin(rate)
    leave = np.stack([margin(rate[..., (pair != k).all(1)]) for k in range(8)])
    return {
        "mean": mean,
        "gap": gap,
        "leave": leave,
        "candidate": (gap >= 0.01 - 1e-12) & (leave.min(0) > 1e-12),
    }


def report():
    if PINS[6957] != LOCK:
        raise ValueError("Wrong forecasts")
    policy = io.load(src.DEST, LOCK)
    law = io.load(echo.file(6926, "law"), PINS[6926])
    pair, side, _, _ = src.flip.data.keys()
    data = io.load(src.flip.data.DEST, PINS[6948])
    np.testing.assert_array_equal(data["pair"], pair)
    rate, diagnostics = integrate(policy, side, law)
    return {
        "run": 6958,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6948, 6957)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": src.METHODS,
        "rules": RULES,
        "layout": "Expected conflict hits by model, reader, true transition rate, decision rule, question. Diagnostics by transition, rule, estimated mean and MSE. Reference s supplied only to last rule.",
    }, {"rate": rate, "diagnostics": diagnostics, **screen(rate, pair)}


if __name__ == "__main__":
    io.save(DEST, *report())
