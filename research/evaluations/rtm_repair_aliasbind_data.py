"""R7036. Fixed natural-language requests and endpoint diagnostics."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "3c482c438b41ee6a91d01c7d93e4906f424f627a"
MODELS = ("qwen", "gemma")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-aliasbind-{label}.json"


DEST = file(7036, "data")


def questions():
    from rtm_repair_aliasbind_queries import DESCRIPTIONS, EN, KO

    idx = np.array(list(np.ndindex(8, 2, 2, 2)))[
        np.random.default_rng(703607).permutation(64)
    ]
    prompts = []
    for g, lang, side, v in idx:
        text = (EN, KO)[lang][g][side][v]
        tail = (
            f"Request: {text}\nWhich operation was requested?\nAnswer:",
            f"요청: {text}\n어떤 작업을 요청했나요?\n답:",
        )[lang]
        a, b = DESCRIPTIONS[g]
        prompts.append([f"A. {a}\nB. {b}\n{tail}", f"A. {b}\nB. {a}\n{tail}"])
    return idx, np.array(prompts)


def infer(reference, observed):
    """Compare a single endpoint response with the two candidate functions."""
    hits = np.asarray(reference) == observed
    if hits.shape != (2,):
        raise ValueError("Expected two candidates")
    if hits.all():
        return 0
    if not hits.any():
        raise ValueError("No matching function")
    return 1 if hits[0] else -1


def traces(outputs):
    if outputs.shape != (8, 2, 2, 4):
        raise ValueError("Missing test cases")
    inferred = np.empty((8, 2, 4), dtype=np.int8)
    for g, m, t in np.ndindex(8, 2, 4):
        inferred[g, m, t] = infer(outputs[g, 0, :, t], outputs[g, m, 0, t])
    if (
        inferred[:, :, 0].any()
        or not (inferred[:, :, 1:] == np.array([1, -1])[:, None]).all()
    ):
        raise ValueError("Ambiguous intervention or diagnostic mismatch")
    return inferred


def report():
    import rtm_repair_aliasbind_tools as tools
    import rtm_repair_plainbind_data as old

    index, prompt = questions()
    ref = io.load(old.DEST, PINS[7030])
    old_requests = {p.splitlines()[2] for p in ref["route"].flat}
    requests = {p.splitlines()[2] for p in prompt.flat}
    if len(requests) != 64 or requests & old_requests:
        raise ValueError("Repeated request")
    inputs, outputs = tools.library()
    data = {
        "index": index,
        "prompt": prompt,
        "inputs": inputs,
        "outputs": outputs,
        "signal": traces(outputs),
        "coef": ref["coef"][:, 3, 2:],
    }
    return {
        "run": 7036,
        "registration": REG,
        "sources": [PINS[7030]],
        "layout": "Index is group, language EN/KO, target operation, variant. Prompt adds display order. Outputs by pair, true map, endpoint, probe (passive, historical, fresh, held-out). Signal inferred from endpoint zero. No target, diagnostic outcome or live map in model text. Coef carries the short selector slopes.",
    }, data


if __name__ == "__main__":
    io.save(DEST, *report())
