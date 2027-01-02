"""R7094. Feed the first two live results back into subsequent endpoint selection."""

import numpy as np
import rtm_repair_livereuse_policy as src
from rtm_repair_casewrite_score import CORRUPTION
from rtm_repair_pairaudit_score import draws
from rtm_repair_unique_score import DIRECT

io, PINS = src.io, src.PINS
DEST = src.file(7094, "score")
COMMIT = "c5666fd96ee00051aa871981b518088842428b93"
LOCK = "9b46ce45b85d3af59bb46019c2d924ee5cd2db3f9c23270410e401fd0cb183be"


def evaluate(obs, choice, index):
    if choice.shape != (2, 4, 15, 256) or not np.isin(choice, (-1, 0, 1)).all():
        raise ValueError("Invalid predictions")
    (d, a, e, k, i, j, _), prob = draws()
    prob = prob[:, 1]
    rates = np.empty((2, 5, 3, 2, 15, 256))
    modes = np.empty((8, 2, 5, 3, 2, 15, 3))
    prior = 1 - 2 * a
    orientation = 1 - 2 * d
    for g, rows in enumerate(obs["rows"]):
        stored = np.where(index[rows, 1] == 0, e[:, None], k[:, None])
        # Each request uses just its current memory assignment.
        values = choice[..., rows].transpose(1, 3, 0, 2)
        old = values[stored, np.arange(32)].transpose(0, 2, 3, 1)
        first = np.stack([obs["live"][i, g, 0], obs["live"][j, g, 1]], axis=-1)
        rule = src.decide(
            prior[:, None, None], old[..., :2], first[:, None, None, :], obs["rule"]
        )
        relative = rule.transpose(0, 3, 1, 2)
        for idx, key in enumerate((-1, 0, 1)):
            modes[g, ..., idx] = np.einsum(
                "rpn,nsbm->rpsbm", prob, relative == key, optimize=True
            )
        use = relative[..., None]
        # The bypass replaces the usual reader for all remaining tickets.
        selected = np.where(
            use == 0, old[:, None, :, 3:4, 2:], use * old[:, None, :, :, 2:]
        )
        sign = (prior * orientation)[:, None, None, None, None]
        expected = np.einsum("rpn,nsbmt->rpsbmt", prob, selected * sign, optimize=True)
        direct = np.einsum(
            "rpn,nt->rpt", prob, orientation[:, None] * first, optimize=True
        )
        truth = 1 - 2 * index[rows, 2]
        rates[..., rows[:2]] = 0.5 + 0.5 * direct[..., None, None, None, :] * truth[:2]
        rates[..., rows[2:]] = 0.5 + 0.5 * expected * truth[2:]
    return rates, modes


def compare(rate, reference, index, position, passed):
    def gap(rows):
        old = reference[0, 1, 0][..., rows].mean(-1)
        recent = rate[0, 0][..., rows].mean(-1)
        any_live = recent[:, :, DIRECT].max((0, 2))
        paid = old[[0, 1, 2, 3]][:, :, DIRECT].max((0, 2))
        uniform = (1 - 2 / 32) * old[4] + 2 / 32
        best = np.maximum.reduce([any_live, paid, uniform[:, DIRECT].max(-1)])
        return np.column_stack(
            (
                recent[0, :, 9] - old[3, :, 9],
                old[0, :, 9] - recent[:, :, 9].max(0),
                old[0, :, 9] - best,
            )
        )

    delta = gap(np.ones(256, bool))
    leave = np.stack([gap(index[:, 0] != g) for g in range(8)])
    accepted = passed[:, None] & (delta >= 0.01 - 1e-12) & (leave.min(0) > 1e-12)
    return {
        "mean": np.stack(
            [rate[..., position < n].mean(-1) for n in src.stream.LENGTHS]
        ),
        "language": np.stack(
            [rate[..., index[:, 1] == lng].mean(-1) for lng in (0, 1)]
        ),
        "delta": delta,
        "leave": leave,
        "accepted": accepted,
        "both": accepted.all(0),
    }


def report():
    if PINS[7093] != LOCK:
        raise ValueError("Changed rules")
    obs = io.load(src.DEST, LOCK)
    panel = io.load(src.prev.DEST, PINS[7081])
    fixed = io.load(src.prev.file(7084, "policy"), PINS[7084])
    exposure = io.load(src.stream.DEST, PINS[7087])
    baseline = io.load(src.stream.file(7088, "score"), PINS[7088])
    rate, modes = evaluate(obs, fixed["choice"], panel["index"])
    return {
        "run": 7094,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7081, 7084, 7087, 7088, 7093)],
        "commit": COMMIT,
        "freeze": LOCK,
        "strategies": src.STRATEGIES,
        "layout": "Shared vs independent, noise, strategy, model, reader, request. Modes add group first and replace request with reverse, bypass and keep. Mean adds length first. Contrast first update with no update, two past checks with best update, then past checks with best paid direct control including updates.",
    }, {
        "rate": rate,
        "modes": modes,
        "noise": CORRUPTION,
        **compare(
            rate,
            baseline["rate"],
            panel["index"],
            exposure["position"],
            fixed["passed"],
        ),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
