"""R8422. Change only the terminal punctuation in held-out request pairs."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "6e1f73696381c3bc8594c9bf31645f5b81cd7e05"
MODELS = ("qwen", "gemma")
NAMES = ("data", *MODELS, "policy", "score", "verify")


def file(n, label):
    if n not in range(8422, 8428) or label != NAMES[n - 8422]:
        raise ValueError("Invalid run or label")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotwoend-{label}.json"


def read(n):
    if n not in range(8422, 8428):
        raise ValueError("Invalid run")
    return io.load(file(n, NAMES[n - 8422]), PINS[n])


def transform(text, dot):
    """Touch only the final punctuation of the task, never its wrapper."""
    before, op, rest = text.partition("“")
    if op:
        body, close, after = rest.partition("”")
        if not close or "“" in rest or "”" in after:
            raise ValueError("Expected one complete quotation")
    else:
        before, body, after = "", text, ""
        close = ""
    base = body.rstrip(".?")
    if not base or base[-1].isspace():
        raise ValueError("Missing request body")
    return before + op + base + ("." if dot else "") + close + after


def truth():
    from rtm_repair_memotwoend_prompts import FAMILIES
    from rtm_repair_memotwoquote_data import actions

    single = actions(FAMILIES, 842202)
    ids = np.random.default_rng(842202).permutation(672)
    order, end = ids % 336, ids // 336
    result = {k: single[k][order] for k in ("kind", "language", "group")}
    text = np.array(
        [transform(t, flag) for t, flag in zip(single["text"][order], end, strict=True)]
    )
    if len(set(text)) != 672:
        raise ValueError("Repeated test request")
    return dict(result, text=text, end=end)


def report():
    import rtm_repair_memotwoquote_data as prior

    d = prior.read(8416)
    base = d["bank"][d["index"][:336, 0]]
    test = truth()["text"]
    training = np.concatenate(
        [base, *[np.array([transform(t, dot) for t in base]) for dot in (0, 1)]]
    )
    lines = np.concatenate([training, test])
    outer, inner, quoted = prior.parse(lines)
    if not np.array_equal(outer[:336], outer[336:672]) or not np.array_equal(
        outer[:336], outer[672:1008]
    ):
        raise ValueError("A training wrapper changed")
    for view in (lines, outer, inner):
        if (set(view[:1008]) & set(view[1008:])) - {"[DIRECT]"}:
            raise ValueError("Repeated train/test text or component")
    canonical = np.array([t.rstrip(".?") for t in inner])
    bank, index = np.unique(
        np.stack((lines, outer, inner, canonical), 1).ravel(), return_inverse=True
    )
    return {
        "run": 8422,
        "registration": REG,
        "sources": [PINS[8416]],
        "seeds": [842202],
        "layout": "336 original, 336 unpunctuated, 336 period training requests in matched order, then 672 shuffled test requests. Views: full, outside, inside, stripped inside. No test labels or matching indices.",
    }, {
        "bank": bank,
        "index": index.reshape(-1, 4),
        "quoted": quoted,
        "trainKind": d["trainKind"],
    }


if __name__ == "__main__":
    io.save(file(8422, "data"), *report())
