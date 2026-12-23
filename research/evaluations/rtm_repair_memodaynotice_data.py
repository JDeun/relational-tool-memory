"""R8853. Balanced bilingual report pairs. No truth bits in the input archive."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "beda0b6169b9a5bdd0feea8ffb27e90261155508"
MODELS = ("qwen", "gemma")
NAMES = ("data", "extra", "qwen", "gemma", "policy", "score", "verify")
ARMS = ("off", "copyA", "copyB", "explicitA", "explicitB", "damaged", "restored")


def file(n, label):
    if n not in range(8853, 8860) or NAMES[n - 8853] != label:
        raise ValueError("Invalid source carry study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaynotice-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8853]), PINS[n])


SEED, TIES = 885301, 885302
TIMED = ("direct", "off", "copy", "explicit", "copyBoost", "explicitBoost")


def layout():
    rng = np.random.default_rng(885304)
    bits = np.empty((64, 4, 2), dtype=np.int64)
    display = np.empty((64, 4), dtype=np.int64)
    for i in range(64):
        bits[i] = (rng.permutation(4)[:, None] >> [1, 0]) & 1
        display[i] = rng.permutation([0, 0, 1, 1])
    return bits, display


def labels():
    from rtm_repair_memodaytransfer_service import labels as answer

    source = answer(SEED)["source"]
    bits, _ = layout()
    return {"source": source, "truth": bits, "target": bits[np.arange(64), :, source]}


def report():
    from rtm_repair_memodaynotice_first import ROWS as everyday
    from rtm_repair_memodaynotice_second import ROWS as software
    from rtm_repair_memodayplatform_data import corrupt
    from rtm_repair_memodaytransfer_service import inputs

    obs = inputs(SEED, TIES)
    calls = obs["calls"][0]
    bits, display = layout()
    questions, reports = [], []
    for pair in everyday + software:
        for q, ya, na, yb, nb in pair:
            questions.append(q)
            reports.append(
                [(ya if a else na, yb if b else nb) for a, b in bits[len(reports)]]
            )
    return {
        "run": 8853,
        "registration": REG,
        "sources": [],
        "seeds": [SEED, TIES, 885303, 885304],
        "layout": "English then Korean per question, everyday then software. Reports by A/B, display=1 shows B first. Two historical orders, 24 checks including six noisy replies.",
    }, {
        "histories": obs["histories"],
        "changed": obs["changed"],
        "calls": calls,
        "probe": corrupt(obs["probe"][0], calls, np.random.default_rng(885303))[1],
        "questions": np.asarray(questions),
        "reports": np.asarray(reports),
        "display": display,
    }


if __name__ == "__main__":
    io.save(file(8853, "data"), *report())
