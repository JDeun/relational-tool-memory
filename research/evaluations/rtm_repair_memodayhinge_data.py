"""R9693. Unseen philately and ice sculpture panels for the paired-state test."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayutility_data as prev
from rtm_prefix_locks import PINS

REG = "0fa188d57af4255f7da5409bf0e7d5ccbb1b1885"
NAMES = (
    "data",
    "measure",
    "policy",
    "qwen",
    "gemma",
    "seal",
    "score",
    "verify",
    "cost",
    "check",
)
ARMS = (
    "merged",
    "pair",
    "learnedX",
    "learnedZ",
    "plainX",
    "plainZ",
    "post",
    "off",
    "half",
    "wide",
    "reverse",
    "past",
    "midpoint",
    "one",
    "pooled",
)
TIMED = ARMS[:7]
RADII = (0.0, 0.5, 1.0, 2.0)


def file(n, label):
    if n not in range(9693, 9703) or label != NAMES[n - 9693]:
        raise ValueError("Invalid radius stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayhinge-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9693]), PINS[n])


def meta(n, sources, layout, **extra):
    return dict(
        run=n,
        registration=REG,
        sources=[PINS[k] for k in sources],
        layout=layout,
        **extra,
    )


def prepare(rows, extra, seed):
    import rtm_repair_memodaytrustscale_data as training

    partial = prev.prev
    full = partial.prev
    if rows.shape != (16, 2, 6) or len(set(rows.flat)) != rows.size:
        raise ValueError("Expected 192 distinct sentences")
    questions, reports = full.focus.flatten(rows)
    history = [(s, n) for s, n, _ in full.TRAIN] + [
        (full.focus, 9267),
        (full, 9617),
        (partial, 9648),
        (training, 9658),
        (prev, 9679),
        *extra,
    ]
    for mod, n in history:
        for key, v in mod.read(n).items():
            if key.endswith(("questions", "reports")) and set(rows.flat) & set(v.flat):
                raise ValueError("Repeated language")
    return [n for _, n in history], {
        "questions": questions,
        "reports": reports,
        "index": full.focus.edges(seed),
    }


def report():
    from rtm_repair_memodayhinge_ice import ROWS as ice
    from rtm_repair_memodayhinge_stamps import ROWS as stamps

    sources, out = prepare(np.asarray(stamps + ice), [], 969301)
    return meta(
        9693,
        sources,
        "16 postal and ice sculpture contexts in Korean and English, each with literal or paraphrased questions.",
        seed=969301,
    ), out


if __name__ == "__main__":
    io.save(file(9693, "data"), *report())
