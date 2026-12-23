"""R8913. Balanced bilingual report pairs. Only old reports carry training labels."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "f298a99ac662c185bfe7af8cdd8e73c654666d28"
MODELS = ("qwen", "gemma")
NAMES = ("data", "extra", "qwen", "gemma", "policy", "score", "verify")
ARMS = ("numeric", "linear", "late", "soft", "hard", "erased", "external")


def file(n, label):
    if n not in range(8913, 8920) or NAMES[n - 8913] != label:
        raise ValueError("Invalid source carry study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaythin-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8913]), PINS[n])


SEED, TIES = 891301, 891302


def layout():
    rng = np.random.default_rng(891304)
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
    import rtm_repair_memodayvalve_data as prior
    from rtm_repair_memodayplatform_data import corrupt
    from rtm_repair_memodaythin_first import ROWS as products
    from rtm_repair_memodaythin_second import ROWS as sports
    from rtm_repair_memodaytransfer_service import inputs
    from rtm_repair_memodaytwoslot_data import assignments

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
    old = prior.read(8894)
    if set(questions) & set(old["questions"]) or set(np.asarray(reports).flat) & set(
        old["reports"].flat
    ):
        raise ValueError("Overlapping old examples")
    return {
        "run": 8913,
        "registration": REG,
        "sources": [PINS[8894]],
        "seeds": [SEED, TIES, 891303, 891304, 891305],
        "layout": "English then Korean per question, public infrastructure then garden. The calibration partition contains only prior reports and old labels. Test symbols are ordered per task pair. Reports by A/B, display=1 shows B first. Two historical orders, 24 checks including six noisy replies.",
    }, {
        "trainQuestions": old["questions"],
        "trainReports": old["reports"],
        "trainTruth": prior.labels()["truth"],
        "symbols": assignments(891305)["symbols"],
        "histories": obs["histories"],
        "changed": obs["changed"],
        "calls": calls,
        "probe": corrupt(obs["probe"][0], calls, np.random.default_rng(891303))[1],
        "questions": np.asarray(questions),
        "reports": np.asarray(reports),
        "display": display,
    }


if __name__ == "__main__":
    io.save(file(8913, "data"), *report())
