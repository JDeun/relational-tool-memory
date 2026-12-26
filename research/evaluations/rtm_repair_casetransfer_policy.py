"""R7060. Transfer prior content calibration to held-out input/output descriptions."""

import numpy as np
import rtm_repair_casetransfer_data as src
import rtm_repair_casewrite_policy as base
from rtm_repair_casewrite_score import CORRUPTION
from rtm_repair_roletrust_policy import fit

io, PINS = src.io, src.PINS
DEST = src.file(7060, "policy")
NAMES = (
    "insideFit",
    "blankFit",
    "directFit",
    "directInteraction",
    "exchangeFit",
    "blank",
    "lex",
    "prototype",
    "caseLex",
)
WIDTHS = (3, 2, 3, 5, 3)


def vote(x):
    return np.where(abs(x) <= 1e-12, 0, np.sign(x))


def design(logit, lex, stage, score):
    a, b, y = logit[0], logit[1], logit[stage]
    s = score[stage]
    return tuple(
        np.column_stack(cols)
        for cols in [
            (y, lex, s),
            (a, lex),
            (a, lex, s),
            (a, lex, s, a * abs(s), s * abs(a)),
            (-b, lex, s),
        ]
    )


def train(previous, index, lex):
    """Hold out an entire pair. Decisions to abstain use only the calibration rows."""
    truth = 1 - 2 * index[:, 2]
    clean, bad = [
        design(base.margin(previous["logits"]), lex, k, previous["score"])
        for k in (2, 3)
    ]
    beta = np.zeros((8, len(WIDTHS), max(WIDTHS)))
    advantage = np.empty((5, 2, 8))
    for g in range(8):
        use = index[:, 0] != g
        if use.sum() != 56:
            raise ValueError("Invalid calibration fold")
        for i, (x, n) in enumerate(zip(clean, WIDTHS, strict=True)):
            beta[g, i, :n] = fit(x[use], truth[use])

        def acc(fields, j, use=use, g=g):
            predictions = vote(fields[j][use] @ beta[g, j, : WIDTHS[j]])
            return 0.5 + 0.5 * truth[use] @ predictions / 56

        for k, j in enumerate((0, 2)):
            advantage[:, k, g] = (
                (1 - CORRUPTION) * acc(clean, j)
                + CORRUPTION * acc(bad, j)
                - acc(clean, 1)
            )
    return beta, advantage


def decisions(raw, groups, lex, coef, beta):
    if groups.shape != (64,) or not np.isin(groups, np.arange(8)).all():
        raise ValueError("Only group IDs are allowed")
    logits = raw["logits"]
    score = raw["score"]
    margins = base.margin(logits)

    def panel(k):
        features = design(margins, lex, k, score)
        fitted = [
            (x * beta[groups, i, :n]).sum(-1)
            for i, (x, n) in enumerate(zip(features, WIDTHS, strict=True))
        ]
        return np.stack(
            [*fitted, margins[0], lex, score[k], coef[0] * margins[k] + coef[1] * lex]
        )

    values = np.stack([panel(k) for k in range(2, 7)])
    choices = vote(values)
    local = groups == 3
    expected = np.where(local, 3, 2)
    t = np.arange(64)
    ref = choices[expected - 2, 0, t]
    score_error = max(abs(score[k] - score[2]).max() for k in (0, 1, 2, 4, 6))
    score_error = max(
        score_error,
        abs(score[5] - score[expected, t]).max(),
        abs(score[3] + score[2]).max(),
    )
    checks = np.array(
        [
            abs(logits[[4, 6]] - logits[2]).max(),
            abs(logits[5] - logits[expected, t]).max(),
            abs(raw["ordinaryError"]).max(),
            score_error,
            (choices[[2, 4], 0] != choices[0, 0]).sum(),
            (choices[3, 0] != ref).sum(),
            (raw["ordinaryFirst"] != raw["ordinaryLast"]).sum(),
            (choices[3, 0, local] != choices[0, 0, local]).sum(),
            (choices[0, 0] != choices[1, 0]).sum(),
            (np.sign(score[5, local]) != np.sign(score[2, local])).sum(),
        ]
    )
    return values[:2], choices[:2], checks


def report():
    data = io.load(src.DEST, PINS[7057])
    old = io.load(src.prev.DEST, PINS[7051])
    lex, past = [base.lexical(d["prompt"][:, 0]) for d in (data, old)]
    rows = []
    for j, name in enumerate(src.MODELS):
        prev = io.load(src.prev.file(7052 + j, name), PINS[7052 + j])
        now = io.load(src.file(7058 + j, name), PINS[7058 + j])
        for key in ("historyKey", "historyState", "historyLogits", "axis"):
            if not np.array_equal(prev[key], now[key]):
                raise ValueError("Changed historical examples")
        beta, diff = train(prev, old["index"], past)
        rows.append(
            (
                *decisions(now, data["index"][:, 0], lex, data["coef"][j], beta),
                beta,
                diff,
            )
        )
    margins, choice, checks, beta, gain = (np.stack(v) for v in zip(*rows, strict=True))
    gain = gain.swapaxes(0, 1)
    passed = (
        (checks[:, :3] <= 0.002).all(1)
        & (checks[:, 3] <= 1e-10)
        & (checks[:, 4:7] == 0).all(1)
    )
    return {
        "run": 7060,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7051, 7052, 7053, 7057, 7058, 7059)],
        "methods": NAMES,
        "layout": "Choices by model, intact or inverted cases, reader, ticket. Gate by corruption, model, inside or direct, excluded group. Checks are full and local logit error, ordinary error, score mismatch, restored, localized and ordinary choice discrepancies, localized and total sensitivity, localized score sign changes.",
    }, {
        "gate": gain > 1e-12,
        "gain": gain,
        "choice": choice,
        "checks": checks,
        "beta": beta,
        "passed": passed,
        "margins": margins,
        "lexical": lex,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
