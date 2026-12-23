"""R8948. New bilingual test, same sealed readouts and SQL evidence budget."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "7a4cc8348676d088b1fd828e23ba69a3cf3a4214"
SEED, TIES = 894801, 894802
NAMES = ("data", "extra", "qwen", "gemma", "policy", "score", "verify")
MODELS = ("qwen", "gemma")
ARMS = ("direct", "routed", "earlyDirect", "earlyRouted", "conditional")


def file(n, label):
    if n not in range(8948, 8955) or label != NAMES[n - 8948]:
        raise ValueError("Unknown transfer step")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaynewexit-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8948]), PINS[n])


def layout():
    rng = np.random.default_rng(894804)
    truth = np.empty((64, 4, 2), dtype=np.int64)
    wording = np.empty_like(truth)
    for i in range(64):
        truth[i] = (rng.permutation(4)[:, None] >> [1, 0]) & 1
        rng.permutation(
            [0, 0, 1, 1]
        )  # Same draw sequence as R8927, no display order input.
        for b in (0, 1):
            for sign in (0, 1):
                wording[i, truth[i, :, b] == sign, b] = rng.permutation(2)
    return truth, wording


def labels():
    from rtm_repair_memodaytransfer_service import labels as answer

    source = answer(SEED)["source"]
    truth = layout()[0]
    return {"source": source, "truth": truth, "target": truth[np.arange(64), :, source]}


def panel(pairs, previous):
    rows = np.asarray(pairs)
    if (
        rows.shape != (32, 2, 9)
        or rows.dtype.kind != "U"
        or np.any(np.char.strip(rows) == "")
    ):
        raise ValueError("Expected thirty-two bilingual items")
    rows = rows.reshape(64, 9)
    questions = rows[:, 0]
    bits, wording = layout()
    cols = 1 + 2 * np.arange(2) + (1 - bits) + 4 * wording
    reports = rows[np.arange(64)[:, None, None], cols]
    texts = set(questions) | set(reports.flat)
    if len(texts) != 576 or any(
        texts.intersection(r[key].flat)
        for r in previous
        for key in ("questions", "reports")
    ):
        raise ValueError("A question or report was reused")
    return {"questions": questions, "reports": reports}


def report():
    import rtm_repair_memodayanchorread_data as a
    import rtm_repair_memodaybudgetexit_data as b
    import rtm_repair_memodaythin_data as c
    import rtm_repair_memodayvalve_data as old
    from rtm_repair_memodaynewexit_first import ROWS as library
    from rtm_repair_memodaynewexit_second import ROWS as planetarium
    from rtm_repair_memodayplatform_data import corrupt
    from rtm_repair_memodaytransfer_service import inputs
    from rtm_repair_memodaytwoslot_data import assignments

    contents = panel(
        library + planetarium, [old.read(8894), c.read(8913), a.read(8927)]
    )
    obs = inputs(SEED, TIES)
    calls = obs["calls"][0]
    probe = corrupt(obs["probe"][0], calls, np.random.default_rng(894803))[1]
    readers = {
        k: v for k, v in b.read(8941).items() if k.startswith(("qwen_", "gemma_"))
    }
    if len(readers) != 12:
        raise ValueError("Both frozen readouts required")
    return {
        "run": 8948,
        "registration": REG,
        "sources": [PINS[n] for n in (8894, 8913, 8927, 8941)],
        "seeds": list(range(894801, 894806)),
        "layout": "Seed lending library then planetarium, 16 questions in English and Korean per task. Same trained readouts, new bilingual rows and new source histories. 24 checks including six corrupted replies.",
    }, contents | readers | {
        "symbols": assignments(894805)["symbols"],
        "histories": obs["histories"],
        "changed": obs["changed"],
        "calls": calls,
        "probe": probe,
    }


if __name__ == "__main__":
    io.save(file(8948, "data"), *report())
