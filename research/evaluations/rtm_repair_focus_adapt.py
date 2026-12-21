"""R6409. Score adaptation before accessing the current episode's outcome."""

import numpy as np
import rtm_repair_focus_history as history

drift = history.drift
PINS = drift.PINS
io = drift.io
DEST = drift.score.data.file(6409, "adapt")


def gates(rate, fixed):
    # An aggregate reference must be one fixed policy throughout the grid.
    avg = rate.mean(-1) - fixed.mean(-2).max(-1)[..., None]
    worst = (rate - fixed[..., None, :, 1]).min(-1)
    ends = np.stack(
        [
            rate[..., 0] - fixed[..., None, 0, 0],
            rate[..., -1] - fixed[..., None, -1, 2],
        ],
        -1,
    )
    checks = np.stack(
        [avg >= 0.003 - 1e-12, worst >= -0.005 - 1e-12, ends.min(-1) >= -0.006 - 1e-12],
        -1,
    )
    return avg, worst, ends, checks


def report():
    fixed = io.load(drift.DEST, PINS[6407])["rate"]
    h = io.load(history.DEST, PINS[6408])
    odds = np.stack([h["choice" + str(n)] for n in history.COUNTS])
    rates = np.einsum("msarjk,nrj->msanrk", fixed, odds, optimize=True)
    avg, worst, ends, passed = gates(rates[:, :, 0, :, :, 0], fixed[:, :, 0, :, :, 0])
    external = rates[:, :, drift.score.policy.EXT, :, :, 0].mean(-1).max(2)
    return {
        "run": 6409,
        "registration": drift.REG,
        "sources": [PINS[6407], PINS[6408]],
        "layout": "Model, seed, reader, sample size, drift, mechanism. Primary checks by model, seed, size, criterion. Adaptive average against the best single fixed average. External control gets identical adaptive history.",
    }, {
        "rate": rates,
        "gain": avg,
        "worst": worst,
        "ends": ends,
        "checks": passed,
        "external": external,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
