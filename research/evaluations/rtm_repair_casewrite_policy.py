"""R7054. Compare case writes with exactly the same retrieved score used externally."""

import numpy as np
import rtm_repair_casewrite_data as src
from rtm_repair_dispatch_policy import lexical
from rtm_repair_roletrust_policy import fit

io, PINS = src.io, src.PINS
DEST = src.file(7054, "policy")
NAMES = (
    "caseLex",
    "case",
    "blankLex",
    "blank",
    "exchange",
    "exchangeLex",
    "lex",
    "prototype",
    "directFit",
)


def historical(keys, index, receipt):
    """One example per role from the opposite variant for each held-out record."""
    x = keys.astype(float)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    scores = []
    for i, (g, lang, _, variant) in enumerate(index):
        mask = (index[:, 0] == g) & (index[:, 1] == lang) & (index[:, 3] != variant)
        if mask.sum() != 2 or receipt[mask].sum() != 0:
            raise ValueError("Expected one support per role")
        mid = x[mask].mean(0)
        diff = (receipt[mask] @ x[mask]) / 2
        if not diff @ diff > 0:
            raise ValueError("Ambiguous historical keys")
        scores.append(np.clip((x[i] - mid) @ diff / (diff @ diff), -1.0, 1.0))
    return np.array(scores)


def margin(logits):
    return logits.astype(float) @ np.array([1, -1]) @ np.array([1, -1])


def decisions(raw, group, history_index, receipt, coef, lex, hlex):
    old = historical(raw["historyKey"], history_index, receipt)
    training = np.column_stack([margin(raw["historyLogits"]), hlex, old])
    weights = []
    for g in range(8):
        keep = history_index[:, 0] != g
        weights.append(fit(training[keep], receipt[keep]))
    weights = np.stack(weights)
    a, b, good, bad, restored = margin(raw["logits"])

    def signed(x):
        return np.where(abs(x) <= 1e-12, 0, np.sign(x))

    def adjust(x):
        return coef[0] * x + coef[1] * lex

    def panel(y, s):
        direct = (weights[group] * np.column_stack([a, lex, s])).sum(-1)
        return np.stack([adjust(y), y, adjust(a), a, -b, adjust(-b), lex, s, direct])

    values = np.stack([panel(good, raw["score"][2]), panel(bad, raw["score"][3])])
    votes = signed(values)
    checks = np.array(
        [
            abs(raw["logits"][2] - raw["logits"][4]).max(),
            abs(raw["ordinaryError"]).max(),
            np.count_nonzero(signed(adjust(restored)) != votes[0, 0]),
            np.count_nonzero(raw["ordinaryFirst"] != raw["ordinaryLast"]),
            np.count_nonzero(votes[0, 0] != votes[1, 0]),
            np.count_nonzero(votes[0, 0] != votes[0, 2]),
        ]
    )
    return votes, values, weights, old, checks


def report():
    data = io.load(src.DEST, PINS[7051])
    lex, hlex = [lexical(data[k][:, 0]) for k in ("prompt", "history")]
    rows = []
    for j, name in enumerate(src.MODELS):
        raw = io.load(src.file(7052 + j, name), PINS[7052 + j])
        rows.append(
            decisions(
                raw,
                data["index"][:, 0],
                data["historyIndex"],
                data["receipt"],
                data["coef"][j],
                lex,
                hlex,
            )
        )
    choice, margins, beta, old, checks = (np.stack(x) for x in zip(*rows, strict=True))
    passed = (checks[:, :2] <= 0.002).all(1) & (checks[:, 2:4] == 0).all(1)
    return {
        "run": 7054,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7051, 7052, 7053)],
        "methods": NAMES,
        "layout": "Model, good or inverted local pairing, reader, ticket. Direct fit excludes the test group. Checks give restored and ordinary logit errors, restored choice and ordinary choice changes, changed choices on inversion and vs disabled write.",
    }, {
        "choice": choice,
        "margins": margins,
        "beta": beta,
        "historyScore": old,
        "checks": checks,
        "passed": passed,
        "lexical": lex,
        "historyLexical": hlex,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
