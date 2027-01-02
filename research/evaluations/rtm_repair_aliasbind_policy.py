"""R7039. Freeze paired decisions for either retrieved mapping before utility."""

import numpy as np
import rtm_repair_aliasbind_data as src
import rtm_repair_dispatch_policy as text

io, PINS = src.io, src.PINS
DEST = src.file(7039, "policy")
METHODS = (
    "inside",
    "disabled",
    "direct",
    "constantExchange",
    "lexical",
    "directLex",
    "constantExchangeLex",
)


def choose(raw, coef, lexical):
    logits = raw["logits"].astype(float)
    if (
        logits.shape != (3, 64, 2, 2)
        or lexical.shape != (64,)
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Invalid capture or lexical score")

    def sign(x):
        return np.where(abs(x) <= 1e-12, 0, np.sign(x))

    normal, swap, corrected = logits @ np.array([1, -1]) @ np.array([1, -1])
    w, t = coef
    rows = []
    for m in (1, -1):
        rows.append(
            np.stack(
                [
                    normal if m == 1 else swap,
                    normal,
                    m * normal,
                    -m * swap,
                    m * lexical,
                    m * (w * normal + t * lexical),
                    m * (-w * swap + t * lexical),
                ]
            )
        )
    checks = np.array(
        [
            abs(logits[0] - logits[2]).max(),
            abs(raw["ordinaryError"]).max(),
            np.count_nonzero(sign(normal) != sign(corrected)),
            np.count_nonzero(raw["ordinaryFirst"] != raw["ordinaryLast"]),
            np.count_nonzero(sign(normal) != sign(swap)),
            np.count_nonzero(sign(normal) * sign(swap) < 0),
        ]
    )
    margins = np.stack(rows, axis=1)
    return sign(margins), margins, checks


def check_receipts(raw, data):
    g, _, _, v = data["index"].T
    binding = np.repeat(np.array([[1], [-1], [1]]), 64, axis=1)
    expected = binding[:, :, None] * np.stack([np.ones(64), 1 - 2 * v, v], 1)
    for k in range(3):
        if not np.array_equal(data["signal"][g, k % 2, 1], binding[k]):
            raise ValueError("Wrong historical response")
    if not np.array_equal(raw["receipts"], expected) or not np.array_equal(
        raw["binding"], binding
    ):
        raise ValueError("Record disagrees with the inferred mapping")


def report():
    data = io.load(src.DEST, PINS[7036])
    lex = text.lexical(data["prompt"][:, 0])
    results = []
    for j, model in enumerate(src.MODELS):
        raw = io.load(src.file(7037 + j, model), PINS[7037 + j])
        check_receipts(raw, data)
        results.append(choose(raw, data["coef"][j], lex))
    choice, margins, checks = [np.stack(rows) for rows in zip(*results, strict=True)]
    passed = (checks[:, :2] <= 0.002).all(1) & (checks[:, 2:4] == 0).all(1)
    return {
        "run": 7039,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7036, 7037, 7038)],
        "methods": METHODS,
        "layout": "Model, reader, inferred normal or exchanged map, ticket. Checks are restored and ordinary logit errors, changed restored and ordinary decisions, changed and fully reversed paired decisions after exchange.",
    }, {
        "choice": choice,
        "margins": margins,
        "checks": checks,
        "passed": passed,
        "lexical": lex,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
