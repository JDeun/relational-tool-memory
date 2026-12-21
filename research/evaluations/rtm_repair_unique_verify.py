"""R7086. Rebuild frozen readers and expected outcomes on distinct inputs."""

import numpy as np
import rtm_repair_axisprobe_data as old
import rtm_repair_unique_check as check
import rtm_repair_unique_data as src
from rtm_repair_aliasbind_verify import reference
from rtm_repair_anchorkey_verify import read, vote
from rtm_repair_casewrite_verify import margin

io, PINS = src.io, src.PINS
DEST = src.file(7086, "verify")
DIRECT = (1, 2, 3, 4, 5, 6, 7, 10, 12, 13, 14)


def frozen(data, previous):
    """Check both R7075 models before selecting any group-specific coefficients."""
    for name, shape in (("beta", (2, 8, 3, 7)), ("slope", (2, 8))):
        if not np.array_equal(read(data, name, shape), read(previous, name, shape)):
            raise ValueError("Changed frozen R7075 calibration")


def gates(individual, pooled):
    """Both labeled supports must agree with a nonzero aggregate vote."""
    if individual.shape != (256, 2) or not np.isfinite(individual).all():
        raise ValueError("Missing individual support scores")
    first, second = vote(individual).T
    x = np.stack([first, -first, -first, first])
    y = np.stack([second, -second, second, -second])
    return (x != 0) & (x == y) & (x == vote(pooled))


def readers(raw, groups, h, beta, slope, individual):
    """Evaluate each held-out group with its frozen R7075 weights."""
    logits = read(raw, "logits", (11, 256, 2, 2))
    scores = read(raw, "score", (11, 256, 3))
    margins = margin(logits)
    gate = gates(individual, scores[1:5, :, 0])
    decisions = np.zeros((4, 15, 256), dtype=np.int8)
    for g in range(8):
        rows = np.flatnonzero(groups == g)
        if len(rows) != 32:
            raise ValueError("Expected 32 requests per operation pair")
        a = margins[0, rows]
        for state in range(4):
            y = margins[1 + state, rows]
            composite = margins[5 + state, rows]
            s, o, w = scores[1 + state, rows].T
            signals = np.stack([s, o, w, h[state, rows]])
            z = beta[g, 1, 1:5] @ signals
            inside = beta[g, 0, 0] * y + beta[g, 0, 1:5] @ signals
            direct = beta[g, 1, 0] * a + z
            interaction = beta[g, 2] @ np.vstack((a, signals, a * abs(s), s * abs(a)))
            use = gate[state, rows]
            values = np.stack(
                [
                    inside,
                    direct,
                    interaction,
                    a,
                    *signals,
                    y,
                    composite,
                    a + slope[g] * s,
                    np.where(use, y, a),
                    np.where(use, s, a),
                    z,
                    a + slope[g] * np.tanh(z / 2),
                ]
            )
            decisions[state][:, rows] = vote(values)

    expected = np.where(groups == 2, 6, 5)
    tickets = np.arange(256)
    local = logits[expected, tickets]
    errors = np.array(
        [
            abs(logits[9] - local).max(),
            abs(logits[10] - logits[5]).max(),
            abs(read(raw, "ordinaryError", (24,))).max(),
        ]
    )
    passed = (
        errors.max() <= 0.002
        and np.array_equal(vote(margins[9]), vote(margins[expected, tickets]))
        and np.array_equal(vote(margins[10]), vote(margins[5]))
        and np.array_equal(
            read(raw, "ordinaryFirst", (24,)), read(raw, "ordinaryLast", (24,))
        )
    )
    return decisions, gate, passed, errors


def expected(choice, index):
    """Enumerate map outcomes; only clean and full inversion enter this mixture."""
    if choice.shape != (2, 4, 15, 256) or not np.isin(choice, (-1, 0, 1)).all():
        raise ValueError("Invalid reader decisions")
    target = 1 - 2 * index[:, 2].astype(int)
    joint = reference()["joint"]
    conditional = np.zeros((5, 5, 2, 2, 15, 256))
    for truth, stored in np.ndindex(2, 2):
        selected = choice[:, :2] * (1 - 2 * stored)
        hit = np.where(selected == 0, 0.5, selected == target * (1 - 2 * truth))
        conditional += joint[:, :, truth, stored, None, None, None, None] * hit
    clean, inverted = conditional[:, :, :, 0], conditional[:, :, :, 1]
    rate = np.stack(
        [((10 - n) * clean + n * inverted) / 10 for n in (0, 1, 3, 5, 10)], axis=2
    )

    def gaps(keep):
        avg = rate[1, 1, 0][..., keep].mean(-1)
        return np.column_stack(
            [
                avg[:, 8] - avg[:, 3],
                avg[:, 9] - avg[:, 8],
                avg[:, 9] - avg[:, DIRECT].max(1),
            ]
        )

    return {
        "rate": rate,
        "delta": gaps(np.ones(256, dtype=bool)),
        "leave": np.stack([gaps(index[:, 0] != g) for g in range(8)]),
    }


def verify(data, previous, history, captures, policy, score):
    frozen(data, previous)
    h = read(data, "character", (4, 256))
    geometry = []
    rows = []
    for past, raw, beta, slope in zip(
        history, captures, previous["beta"], previous["slope"], strict=True
    ):
        for key in ("historyParts", "historyState", "historyTokens", "head", "gain"):
            if not np.array_equal(past[key], raw[key]):
                raise ValueError(f"Changed R7073/74 {key}")
        geometry.append(check.physical(data, raw, beta))
        individual = check.individual(data, raw)
        rows.append(readers(raw, data["index"][:, 0], h, beta, slope, individual))
    geometry = np.stack(geometry)
    if geometry.shape != (2, 6) or not np.isfinite(geometry).all():
        raise ValueError("Incomplete or nonfinite geometry check")
    choices, gate, restored, logit_error = [
        np.stack(x) for x in zip(*rows, strict=True)
    ]
    if (
        not np.array_equal(policy["choice"], choices)
        or not np.array_equal(policy["gate"], gate)
        or not np.array_equal(policy["passed"], restored)
    ):
        raise ValueError("Incorrect votes, agreement gate or restoration")
    want = expected(choices, data["index"])
    errors = {}
    for key, value in want.items():
        diff = abs(read(score, key, value.shape) - value)
        errors[key + "Error"] = diff.max(-1) if key == "rate" else diff
    worst = max(v.max() for v in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Incorrect expected rates or comparisons")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "geometryError": geometry,
        "logitError": logit_error,
        "restored": restored,
        "checked": np.asarray(want["rate"].size),
        "decisions": np.asarray(choices.size),
        "gates": np.asarray(gate.size),
        "passed": np.asarray(True),
    }


def report():
    history = [
        io.load(old.file(n, name), PINS[n]) for n, name in enumerate(src.MODELS, 7073)
    ]
    previous = io.load(old.file(7075, "policy"), PINS[7075])
    data = io.load(src.DEST, PINS[7081])
    captures = [
        io.load(src.file(n, name), PINS[n]) for n, name in enumerate(src.MODELS, 7082)
    ]
    policy = io.load(src.file(7084, "policy"), PINS[7084])
    score = io.load(src.file(7085, "score"), PINS[7085])
    return {
        "run": 7086,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7073, 7074, 7075, 7081, 7082, 7083, 7084, 7085)],
        "layout": "Check the prior history and output head, frozen calibration, physical writes, 15 readers and agreement gates across four label states. Logit errors compare third-group reversal, restored composite and ordinary bypass. Max error covers expected rates and full and omitted-group comparisons.",
    }, verify(data, previous, history, captures, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
