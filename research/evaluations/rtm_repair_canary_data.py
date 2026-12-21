"""R6933. Evidence writes after a cache intervention on unseen operations."""

import numpy as np
import rtm_repair_dispatch_data as old

io, PINS, MODELS, SIGNS = old.io, old.PINS, old.MODELS, old.SIGNS
REG = "3765d9e3ac62d6d07fefba0270f7195744e016ba"
SEED = 693304
METHODS = (
    "cue",
    "cue_off",
    "joint",
    "explicit",
    "inside",
    "direct",
    "literal",
    "remove",
    "lexical",
    "strong",
    "no_test",
    "swap",
    "oracle",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-canary-{label}.json"


DEST = file(6933, "data")


def keys(seed=SEED):
    j = np.random.default_rng(seed).permutation(64)
    target, lang, version = np.unravel_index(j, (8, 2, 4))
    # Exactly eight targets and eight distractors per tool, balanced sides.
    side = (target + lang + version) % 2
    other = (target + 2 + 2 * (version % 2) + lang) % 8
    pair = np.where(side[:, None] == [0, 1], target[:, None], other[:, None])
    return pair, side, lang, version


def report():
    import rtm_repair_canary_tools as tools
    from rtm_repair_canary_en import EN
    from rtm_repair_canary_ko import KO

    return panel(EN, KO, tools, SEED)


def panel(EN, KO, tools, seed):
    DESCRIPTIONS, library, call = tools.DESCRIPTIONS, tools.library, tools.call

    train = io.load(old.DEST, PINS[6898])
    task = np.array([EN, KO])
    pair, side, lang, version = keys(seed)
    query = task[lang, pair[np.arange(64), side], version]
    if len(set(query)) != 64 or not (np.bincount(pair.ravel()) == 16).all():
        raise ValueError("Unbalanced tasks")
    prompts = []
    route = []
    for row, q, k in zip(pair, query, lang, strict=True):
        ask = (
            "Request: "
            + q
            + "\nIs the requested operation's option enabled?\nA. Enabled\nB. Disabled\nAnswer:"
            if not k
            else "요청: "
            + q
            + "\n요청한 작업의 옵션이 켜져 있나요?\nA. 켜짐\nB. 꺼짐\n답:"
        )
        choose = (
            "Request: " + q + "\nWhich operation is requested?\nAnswer:"
            if not k
            else "요청: " + q + "\n어떤 작업을 요청했나요?\n답:"
        )
        p = []
        r = []
        for a, b in (row, row[::-1]):
            x, y = DESCRIPTIONS[a], DESCRIPTIONS[b]
            p.append(f"Option: {x}. {old.PLACE}\nOption: {y}. {old.PLACE}\n{ask}")
            r.append(f"A. {x}\nB. {y}\n{choose}")
        prompts.append(p)
        route.append(r)
    records, outputs = library()
    if (outputs[..., 0] == outputs[..., 1]).any():
        raise ValueError("Missing paired outputs")
    from rtm_repair_echo_data import file as prev
    from rtm_repair_echo_tools import Recorder

    def probe(tool, sign, stage):
        return call(tool, int(sign > 0), stage)

    traces = []
    for row in pair:
        for s in (0, 1):
            for leak in (True, False):
                recorder = Recorder(int(row[s]), int(row[1 - s]), 0, leak, probe=probe)
                _, history = recorder.trace()
                traces.append(history)
    trace = np.array(traces).reshape(64, 2, 2, 4)
    table = outputs[pair[:, ::-1], 0]
    if not np.array_equal(trace[..., 2], table):
        raise ValueError("Wrong cached response")
    receipt = np.where(trace[..., 2] == table[..., 1, None], 1, -1).astype(np.int8)
    law = io.load(prev(6926, "law"), PINS[6926])
    mean = law["first"][:, 2].sum(0) / law["mass"][:, 2].sum(0)[:, None]
    return {
        "run": 6933,
        "registration": REG,
        "sources": [PINS[6898], PINS[6926]],
        "seed": seed,
        "methods": METHODS,
        "layout": "64 new bilingual requests. Two orders each. A stored + before the intervention. Traces by ticket, strong side, signal and replay step. Two conditional means per signal. No evaluation side array. Three physical probes per tool in disabled and enabled conditions.",
    }, {
        "prompt": np.array(prompts),
        "route": np.array(route),
        "pair": pair,
        "train": train["train"],
        "learn": train["prompt"][:48],
        "trace": trace,
        "receipt": receipt,
        "mean": mean,
        "inputs": records,
        "outputs": outputs,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
