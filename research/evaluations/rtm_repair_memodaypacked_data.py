"""R9007. Fresh bilingual reports with two calibration examples per question."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "da384b936de38e5d10a0250dc137269f4a82232e"
NAMES = ("data", "extra", "qwen", "gemma", "policy", "score", "verify")
ARMS = ("plain", "internal", "late", "erased", "direct", "directLate")
MODELS = ("qwen", "gemma")


def file(n, label):
    if n not in range(9007, 9014) or NAMES[n - 9007] != label:
        raise ValueError("Unknown packed stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaypacked-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9007]), PINS[n])


def layout():
    rng = np.random.default_rng(900704)
    truth = np.empty((64, 4, 2), dtype=np.int64)
    wording = np.empty_like(truth)
    for i in range(64):
        truth[i] = (rng.permutation(4)[:, None] >> [1, 0]) & 1
        for b, s in np.ndindex(2, 2):
            wording[i, truth[i, :, b] == s, b] = rng.permutation(2)
    return truth, wording


def labels(seeds):
    from rtm_repair_memodaypriority_sql import labels as clean

    src = np.stack([clean(seed, 1) for seed in seeds])
    return layout()[0][np.arange(64), :, src]


def texts(rows, earlier):
    rows = np.asarray(rows)
    if (
        rows.shape != (32, 2, 11)
        or rows.dtype.kind != "U"
        or np.any(np.char.strip(rows) == "")
    ):
        raise ValueError("Two languages and eleven fields required")
    now = set(rows.flat)
    if len(now) != 704 or now.intersection(earlier):
        raise ValueError("Repeated report, calibration example or question")
    rows = rows.reshape(64, 11)
    t, w = layout()
    cols = 1 + 2 * np.arange(2) + 1 - t + 4 * w
    reports = rows[np.arange(64)[:, None, None], cols]
    return {"questions": rows[:, 0], "reports": reports, "refs": rows[:, -2:]}


def probes():
    from rtm_repair_memodaypriority_sql import Service

    seeds = np.random.default_rng(900701).integers(1, 2**31, size=4)
    rng = np.random.default_rng(900702)
    a = np.stack([rng.permutation(8)[:3] for _ in range(32)]).reshape(4, 8, 3)
    rng = np.random.default_rng(900703)
    h = np.empty((4, 64, 2, 3), dtype=np.int64)
    y = np.empty((4, 8, 3, 3), dtype=np.int64)
    for w, seed in enumerate(seeds):
        mask = rng.permutation([True] * 6 + [False] * 18).reshape(8, 3)
        with Service(seed, 1) as db:
            h[w] = db.history()
            for g, t in np.ndindex(8, 3):
                y[w, g, t] = db.query(8 * g + a[w, g, t], 0, mask[g, t])
    return {"seeds": seeds, "actions": a, "history": h, "observed": y}


def report():
    import importlib

    from rtm_repair_memodaypacked_first import ROWS as first
    from rtm_repair_memodaypacked_second import ROWS as second
    from rtm_repair_memodaypriority_data import read as recent
    from rtm_repair_memodayvetopeer_data import read as prior

    old = recent(8998)
    obs = probes()
    if (
        np.unique(
            np.r_[obs["seeds"], old["seeds"], old["train_seeds"], prior(9003)["seeds"]]
        ).size
        != 1796
    ):
        raise ValueError("Repeated world")
    earlier = set()
    sources = []
    for tag, n in (
        ("valve", 8894),
        ("thin", 8913),
        ("anchorread", 8927),
        ("pairedhint", 8955),
        ("newexit", 8948),
    ):
        src = importlib.import_module("rtm_repair_memoday" + tag + "_data").read(n)
        for v in src.values():
            if v.dtype.kind == "U":
                earlier.update(v.flat)
        if n == 8948:
            obs.update(
                {k: v for k, v in src.items() if k.startswith(("qwen_", "gemma_"))}
            )
        sources.append(n)
    return {
        "run": 9007,
        "registration": REG,
        "sources": [PINS[n] for n in (*sources, 8998, 9003)],
        "seeds": [900701, 900702, 900703, 900704],
        "layout": "Pottery studio and ferry bilingual questions with disjoint references and reports. Four 70 percent reliability worlds. Three real probes per group. Reused text across worlds. No source targets.",
    }, obs | texts(first + second, earlier)


if __name__ == "__main__":
    io.save(file(9007, "data"), *report())
