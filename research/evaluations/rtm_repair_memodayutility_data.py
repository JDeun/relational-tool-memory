"""R9679. New hot-air balloon and textile museum questions."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaypartial_data as prev
from rtm_prefix_locks import PINS

REG = "eeb77cc2553e90f60ddca4318121bc67ff504a25"
NAMES = ("data", "measure", "fit", "qwen", "gemma", "seal", "score", "verify")
ARMS = (
    "utility",
    "learnedX",
    "learnedZ",
    "plainX",
    "plainZ",
    "post",
    "off",
    "double",
    "linear",
    "unit",
    "reverse",
)
TIMED = tuple(range(7))


def file(n, label):
    if n not in range(9679, 9687) or label != NAMES[n - 9679]:
        raise ValueError("Unknown evidence strength stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayutility-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9679]), PINS[n])


def meta(n, sources, layout, **extra):
    return dict(
        run=n,
        registration=REG,
        sources=[PINS[k] for k in sources],
        layout=layout,
        **extra,
    )


def report():
    import rtm_repair_memodaytrustscale_data as training
    from rtm_repair_memodayutility_balloon import ROWS as balloon
    from rtm_repair_memodayutility_weaving import ROWS as weaving

    full = prev.prev
    rows = np.asarray(balloon + weaving)
    if rows.shape != (16, 2, 6) or len(set(rows.flat)) != rows.size:
        raise ValueError("Expected distinct strings")
    questions, reports = full.focus.flatten(rows)
    history = [(s, n) for s, n, _ in full.TRAIN] + [
        (full.focus, 9267),
        (full, 9617),
        (prev, 9648),
        (training, 9658),
    ]
    for mod, n in history:
        for key, v in mod.read(n).items():
            if key.endswith(("questions", "reports")) and set(rows.flat) & set(v.flat):
                raise ValueError("Repeated language")
    return meta(
        9679,
        [n for _, n in history],
        "Hot air balloon and weaving exhibits. All calibration sentences excluded.",
        seed=967901,
    ), {"questions": questions, "reports": reports, "index": full.focus.edges(967901)}


if __name__ == "__main__":
    io.save(file(9679, "data"), *report())
