"""R8894. Balanced bilingual report pairs. No truth bits in the input archive."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "09516b8c279240a75ca90ec6620b52bd156d0429"
MODELS = ("qwen", "gemma")
NAMES = ("data", "extra", "qwen", "gemma", "policy", "score", "verify")
ARMS = ("off", "copyA", "copyB", "explicitA", "explicitB", "damaged", "restored")


def file(n, label):
    if n not in range(8894, 8901) or NAMES[n - 8894] != label:
        raise ValueError("Invalid source carry study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayvalve-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8894]), PINS[n])


SEED, TIES = 889401, 889402
TIMED = ("direct", "plainCopy", "gateCopy", "gateExplicit", "gateOff")


def layout():
    rng = np.random.default_rng(889404)
    bits = np.empty((64, 4, 2), dtype=np.int64)
    display = np.empty((64, 4), dtype=np.int64)
    wording = np.zeros_like(bits)
    for i in range(64):
        bits[i] = (rng.permutation(4)[:, None] >> [1, 0]) & 1
        display[i] = rng.permutation([0, 0, 1, 1])
        for b in (0, 1):
            for sign in (0, 1):
                wording[i, bits[i, :, b] == sign, b] = rng.permutation(2)
    return bits, display, wording


def labels():
    from rtm_repair_memodaytransfer_service import labels as answer

    source = answer(SEED)["source"]
    bits, _, _ = layout()
    return {"source": source, "truth": bits, "target": bits[np.arange(64), :, source]}


def report():
    from rtm_repair_memodayplatform_data import corrupt
    from rtm_repair_memodaytransfer_service import inputs
    from rtm_repair_memodayvalve_first import ROWS as products
    from rtm_repair_memodayvalve_second import ROWS as sports

    obs = inputs(SEED, TIES)
    calls = obs["calls"][0]
    bits, display, wording = layout()
    questions, reports = [], []
    for pair in products + sports:
        for row in pair:
            i = len(questions)
            questions.append(row[0])
            reports.append(
                [
                    [
                        row[1 + 2 * b + 1 - bits[i, j, b] + 4 * wording[i, j, b]]
                        for b in (0, 1)
                    ]
                    for j in range(4)
                ]
            )
    if len(set(np.asarray(reports).flat)) != 512:
        raise ValueError("Every arrival requires a distinct report per source")
    return {
        "run": 8894,
        "registration": REG,
        "sources": [],
        "seeds": [SEED, TIES, 889403, 889404],
        "layout": "English then Korean per question, products then sports. Reports by A/B, display=1 shows B first. Two historical orders, 24 checks including six noisy replies.",
    }, {
        "histories": obs["histories"],
        "changed": obs["changed"],
        "calls": calls,
        "probe": corrupt(obs["probe"][0], calls, np.random.default_rng(889403))[1],
        "questions": np.asarray(questions),
        "reports": np.asarray(reports),
        "display": display,
    }


if __name__ == "__main__":
    io.save(file(8894, "data"), *report())
