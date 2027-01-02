"""R9267. Ask two different questions of exactly the same pair of reports."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaylater_data as old
from rtm_prefix_locks import PINS

REG = "2967bbad879fae4f0b1e4bc7093e599f9ca7be8f"
NAMES = ("data", "train", "fit", "qwen", "policy", "score", "verify")
ARMS = (
    "shared",
    "off",
    "reverse",
    "residual",
    "value",
    "questionSwap",
    "direct",
    "post",
    "concat",
    "postConcat",
)
DIRECT = (6, 7, 8, 9)


def file(n, label):
    if n not in range(9267, 9274) or label != NAMES[n - 9267]:
        raise ValueError("Invalid two-question stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayfocuspair-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9267]), PINS[n])


def edges(seed):
    rng = np.random.default_rng(seed)
    cycle = np.array([3, 2, 0, 1])
    square = np.column_stack((cycle, np.roll(cycle, -1)))
    out = []
    for _ in range(16):
        pair = square[rng.permutation(4)]
        reverse = rng.integers(2, size=4).astype(bool)
        pair[reverse] = pair[reverse, ::-1]
        out.append(pair)
    return np.repeat(out, 4, axis=0)


def labels(index):
    q = np.arange(64) // 2 % 2
    facts = np.array([[1, 1], [1, 0], [0, 1], [0, 0]])
    return facts[index, q[:, None, None]]


def training(source):
    bank = source["train_reports"][:, :, 0]
    truth = source["labels"][:, :, 0]
    result = []
    for i in range(16):
        rows = []
        for lang in range(2):
            j = 4 * i + lang
            words = [
                [bank[k, np.flatnonzero(truth[k] == s)[0]] for s in (1, 0)]
                for k in (j, j + 2)
            ]
            reports = [
                " ".join((a, b) if i % 2 == 0 else (b, a))
                for a in words[0]
                for b in words[1]
            ]
            rows.append(
                [
                    source["train_questions"][j],
                    source["train_questions"][j + 2],
                    *reports,
                ]
            )
        result.append(rows)
    return np.asarray(result)


def flatten(rows):
    if (
        rows.shape != (16, 2, 6)
        or np.any(np.char.strip(rows) == "")
        or np.unique(rows).size != 192
    ):
        raise ValueError("Invalid bilingual panel")
    questions = rows[:, :, :2].transpose(0, 2, 1).reshape(64)
    reports = np.tile(rows[:, :, 2:][:, None], (1, 2, 1, 1)).reshape(64, 4)
    return questions, reports


def experience(seed=926703):
    rng = np.random.default_rng(seed)
    code = rng.choice(10**6, size=(16, 2), replace=False)
    rule = rng.integers(2, size=16)
    left = np.tile(code[None], (2, 1, 1)).repeat(4, axis=1)
    choice = rng.integers(2, size=(2, 16, 1)) ^ np.arange(2)
    action = choice ^ rule[None, :, None] ^ np.arange(2)[:, None, None]
    right = np.stack([code[np.arange(16)[None, :, None], choice], action], axis=-1)
    bad = np.concatenate(
        [start + rng.choice(8, size=4, replace=False) for start in (0, 8)]
    )
    changed = right.copy()
    changed[:, bad, :, 1] ^= 1
    return {"left": left, "right": np.stack([right, changed, right]).repeat(4, axis=2)}


def report():
    from rtm_repair_memodayfocuspair_ferry import ROWS as ferry
    from rtm_repair_memodayfocuspair_theatre import ROWS as theatre

    train = training(old.read(9192))
    test = np.asarray(ferry + theatre)
    if len(ferry) != 8 or len(theatre) != 8 or set(train.flat) & set(test.flat):
        raise ValueError("Unexpected panel split")
    tq, tr = flatten(train)
    eq, er = flatten(test)
    return {
        "run": 9267,
        "registration": REG,
        "sources": [PINS[9192]],
        "seeds": [926701, 926702, 926703],
        "layout": "Slot by context, question and language. Four unique reports per language in YY YN NY NN order. Random edge pairings shared across the two questions and languages. Each case changes a single fact.",
    }, experience() | {
        "train_questions": tq,
        "train_reports": tr,
        "train_index": edges(926701),
        "questions": eq,
        "reports": er,
        "index": edges(926702),
    }


if __name__ == "__main__":
    io.save(file(9267, "data"), *report())
