"""R7088. Spend two calls on a stream with no duplicate inputs."""

import numpy as np
import rtm_repair_streamcheck_policy as src
from rtm_repair_aliasbind_score import Q
from rtm_repair_casewrite_score import CORRUPTION
from rtm_repair_pairaudit_score import draws
from rtm_repair_unique_score import DIRECT

io, PINS = src.io, src.PINS
DEST = src.file(7088, "score")
COMMIT = "356e5e0e2c3f07f22d3099125bbacd7f68b615a7"
LOCK = "7ed0385b310574b8db1cbc0a642f8b233a7be596e0a483160f6d3acf02bc86c9"


def evaluate(data, outputs, choice):
    index = data["index"]
    if choice.shape != (2, 4, 15, 256) or not np.isin(choice, (-1, 0, 1)).all():
        raise ValueError("Expected all four previously captured label states")
    (d, a, e, k, i, j, v), prob = draws()
    result = np.empty((2, 5, 5, 5, 2, 15, 256))
    live_rate = np.empty((2, 5, 5, 256))
    for g in range(8):
        plan = outputs["plan"][g, a, e, i, j, v]
        for lang, stored in enumerate((e, k)):
            rows = np.flatnonzero((index[:, 0] == g) & (index[:, 1] == lang))
            if len(rows) != 16:
                raise ValueError("Missing request")
            corrected = src.SIGNS[stored, None, :] * plan[:, :, 1:]
            use = (corrected[:, :, None, :] == src.SIGNS).all(-1)
            if not (use.sum(-1) == 1).all():
                raise ValueError("Missing corrected label state")
            # Keep only the signed probability of each resulting state. The
            # frozen reader is then reused unchanged for every strategy.
            kernel = use * plan[:, :, 0, None] * (1 - 2 * d[:, None, None])
            mapped = np.einsum("rqpn,nsk->rqpsk", prob, kernel, optimize=True)
            raw = np.einsum(
                "rqpsk,bkmt->rqpsbmt", mapped, choice[..., rows], optimize=True
            )
            live = np.einsum(
                "rqpn,nt->rqpt",
                prob,
                (1 - 2 * d[:, None]) * outputs["liveChoice"][i][:, rows],
                optimize=True,
            )
            direct = live[..., None, None, :]
            # For each marginal ticket either of the two identical-cost
            # fresh checks has the same error law. Use one for both marginals.
            baseline = raw[:, :, :, 4].copy()
            raw[:, :, :, 3] = np.where(outputs["position"][rows] < 2, direct, baseline)
            target = 1 - 2 * index[rows, 2]
            result[..., rows] = 0.5 + 0.5 * raw * target
            live_rate[..., rows] = 0.5 + 0.5 * live * target
    return result, live_rate


def aggregate(rate, live, rows, length):
    if length not in src.LENGTHS or not rows.any():
        raise ValueError("Missing horizon")
    base = rate[..., rows].mean(-1)
    now = live[..., rows].mean(-1)
    # Sampling two distinct positions without replacement yields marginal 2/N.
    uniform = (1 - 2 / length) * base[:, :, :, 4] + (2 / length) * now[..., None, None]
    return np.concatenate([base, uniform[:, :, :, None]], axis=3)


def compare(rate, live, index, position, passed):
    def gap(avg):
        main = avg[0, :, 9]
        same = avg[[1, 2, 3, 5], :, 9].max(0)
        all_paid = avg[[0, 1, 2, 3, 5]][:, :, DIRECT]
        return np.stack(
            [main - same, main - all_paid[0].max(-1), main - all_paid.max((0, 2))],
            axis=-1,
        )

    prefix = np.stack([aggregate(rate, live, position < n, n) for n in src.LENGTHS])
    core = prefix[:, 0, 1, 0]
    delta = gap(core[-1])
    leave = np.stack(
        [gap(aggregate(rate, live, index[:, 0] != g, 32)[0, 1, 0]) for g in range(8)]
    )
    lang = np.stack(
        [aggregate(rate, live, index[:, 1] == lang, 32)[:, 1, 0] for lang in range(2)],
        axis=1,
    )
    accepted = passed[:, None] & (delta >= 0.01 - 1e-12) & (leave.min(0) > 1e-12)
    return {
        "mean": prefix,
        "delta": delta,
        "leave": leave,
        "language": lang,
        "accepted": accepted,
        "both": accepted.all(0),
        "byLength": np.stack([gap(row) for row in core]),
    }


def report():
    if LOCK != PINS[7087]:
        raise ValueError("Observation policy changed")
    panel = io.load(src.prev.DEST, PINS[7081])
    outputs = io.load(src.DEST, LOCK)
    fixed = io.load(src.prev.file(7084, "policy"), PINS[7084])
    rate, live = evaluate(panel, outputs, fixed["choice"])
    return {
        "run": 7088,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7081, 7084, 7087)],
        "freeze": LOCK,
        "commit": COMMIT,
        "strategies": src.STRATEGIES,
        "layout": "Rate indexed by shared or independent errors, q, fresh error, first five strategies, model, reader and request. Mean adds prefix length as first axis and uniform selection as sixth strategy. Primary contrasts: combined write plus replay against best other paid strategy on that reader, best direct with same replay, best direct across paid strategies. Language EN then KO at length 32.",
    }, {
        "q": Q,
        "noise": CORRUPTION,
        "rate": rate,
        "live": live,
        "length": np.array(src.LENGTHS),
        **compare(rate, live, panel["index"], outputs["position"], fixed["passed"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
