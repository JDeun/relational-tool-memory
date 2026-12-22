"""R7786. Purpose descriptions with paired records and independent user requests."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

MODELS = ("qwen", "gemma")
REG = "554dd422ca1c671665c03743a8232f4e69d502c4"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memointent-{label}.json"


DEST = file(7786, "data")
PREFIX = ("Purpose: ", "사용 목적: ")
TAIL = ("\nIn one word, the purpose is", "\n한 단어로 요약한 목적은")


def sentence(s, lang):
    return PREFIX[lang] + str(s) + TAIL[lang]


def question(keys, request, lang):
    if len(keys) != 2 or lang not in (0, 1):
        raise ValueError("Need two records and one request")
    a, b = keys
    if lang == 0:
        return f"Which previous use has the same goal as this request? Choose A or B.\nA: {a}\nB: {b}\nRequest: {request}\nAnswer:"
    return f"다음 요청과 목적이 같은 과거 사용 사례를 A와 B 중에서 고르세요.\nA: {a}\nB: {b}\n요청: {request}\n정답:"


def report():
    import rtm_repair_memoeditmap_data as old
    import rtm_repair_memointent_first as first
    import rtm_repair_memointent_second as second

    items = (*first.pairs(), *second.pairs())
    text = np.asarray([x[1:] for x in items])
    group = np.asarray([x[0] for x in items])
    if (
        text.shape != (64, 2, 4)
        or len(set(group)) != 16
        or not (group.reshape(16, 4) == group[::4, None]).all()
    ):
        raise ValueError("Expected sixteen groups")
    if any(
        not s.strip() or s != s.strip() or len(s) > 108 or "\n" in s for s in text.flat
    ):
        raise ValueError("Unexpected purposes")
    if len(set(text.flat)) != text.size:
        raise ValueError("Duplicate statement")
    general = io.load(old.DEST, PINS[7771])["general"]
    if len(general) != 24:
        raise ValueError("Changed controls")
    return {
        "run": 7786,
        "registration": REG,
        "sources": [PINS[7771]],
        "layout": "64 pairs in groups of four, English and Korean, then two past descriptions and two separate paraphrases. Never send both requests in a prompt.",
    }, {"texts": text, "groups": group, "general": general}


if __name__ == "__main__":
    io.save(DEST, *report())
