"""R8927. Balanced bilingual report pairs. Only old reports carry training labels."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "02307753eed3987f4c2eff38e0c6d62054756ba6"
MODELS = ("qwen", "gemma")
NAMES = ("data", "extra", "qwen", "gemma", "policy", "score", "verify")
ARMS = ("previous", "linear", "late", "residual", "skip", "erased", "external")


def file(n, label):
    if n not in range(8927, 8934) or NAMES[n - 8927] != label:
        raise ValueError("Invalid source carry study")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayanchorread-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 8927]), PINS[n])


SEED, TIES = 892701, 892702


def layout():
    rng = np.random.default_rng(892704)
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
    from rtm_repair_memodayanchorread_first import ROWS as galleries
    from rtm_repair_memodayanchorread_second import ROWS as music
    from rtm_repair_memodayplatform_data import corrupt
    from rtm_repair_memodaytransfer_service import inputs
    from rtm_repair_memodaytwoslot_data import assignments

    obs = inputs(SEED, TIES)
    calls = obs["calls"][0]
    bits, display, wording = layout()
    questions, reports = [], []
    for pair in galleries + music:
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
    import rtm_repair_memodaythin_data as previous

    novel = previous.read(8913)
    if set(questions) & set(novel["questions"]) or set(np.asarray(reports).flat) & set(
        novel["reports"].flat
    ):
        raise ValueError("Old test item reused")
    old = prior.read(8894)
    if set(questions) & set(old["questions"]) or set(np.asarray(reports).flat) & set(
        old["reports"].flat
    ):
        raise ValueError("Overlapping old examples")
    return {
        "run": 8927,
        "registration": REG,
        "sources": [PINS[8894], PINS[8913]],
        "seeds": [SEED, TIES, 892703, 892704, 892705],
        "layout": "English then Korean per question, museums then music. The calibration partition contains only prior reports and old labels. Test symbols are ordered per task pair. Reports by A/B, display=1 shows B first. Two historical orders, 24 checks including six noisy replies.",
    }, {
        "trainQuestions": old["questions"],
        "trainReports": old["reports"],
        "trainTruth": prior.labels()["truth"],
        "symbols": assignments(892705)["symbols"],
        "histories": obs["histories"],
        "changed": obs["changed"],
        "calls": calls,
        "probe": corrupt(obs["probe"][0], calls, np.random.default_rng(892703))[1],
        "questions": np.asarray(questions),
        "reports": np.asarray(reports),
        "display": display,
    }


if __name__ == "__main__":
    io.save(file(8927, "data"), *report())
