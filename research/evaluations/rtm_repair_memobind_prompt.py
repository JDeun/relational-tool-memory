"""Construct source probes separately from calls, answers and realized histories."""

import re
from functools import cache

import numpy as np
from rtm_repair_apimemo_run import part
from rtm_repair_memobind_data import ROWS


def prompts(tok, d):
    @cache
    def encode(t, bos=False):
        return part(tok, t, bos)

    def show(lines, options, lang, rev):
        # Encode the two names in quoted fields independently of their positions.
        chunks = []
        for line in lines:
            chunks.extend(re.split('("[A-Za-z]{4}")', str(line)))
            chunks.append("\n")
        chunks.extend(
            [
                "A. ",
                options[rev],
                "\nB. ",
                options[1 - rev],
                ("\nAnswer (A or B):", "\n정답 (A 또는 B):")[lang],
            ]
        )
        ids = []
        for t in chunks:
            if t:
                ids.extend(encode(str(t), not ids))
        return ids

    main, name, function, role = [], [], [], []
    for i, l, m, k, s, rev in ROWS:
        x, a, b = d["runs"][i, 2]
        lead = ("Call arguments ", "함수 인수 ")[l] + x
        slip = ("Printed slip value ", "전표 값 ")[l] + (a, b)[s]
        lines = (*d["headers"][i, l, m], lead, slip, d["instructions"][i, l, k])
        main.append(show(lines, (a, b), l, rev))
    for i, l, k, rev in np.ndindex(32, 2, 2, 2):
        options = d["aliases"][i]
        ask_name = (
            "Which source should supply the answer?",
            "어느 출처에서 답을 가져와야 하나요?",
        )[l]
        ask_function = (
            "Which name refers to the function?",
            "어느 이름이 함수를 가리키나요?",
        )[l]
        name.append(show((d["instructions"][i, l, k], ask_name), options, l, rev))
        function.append(show((*d["headers"][i, l, k], ask_function), options, l, rev))
    for i, l, m, k, flip, rev in np.ndindex(32, 2, 2, 2, 2, 2):
        ask = (
            "Which source should supply the answer?",
            "어느 출처에서 답을 가져와야 하나요?",
        )[l]
        options = (("function", "printed slip"), ("함수", "전표"))[l]
        lines = (
            *d["headers"][i, l, m, :: 1 - 2 * flip],
            d["instructions"][i, l, k],
            ask,
        )
        role.append(show(lines, options, l, rev))
    for group in (main, name, function, role):
        if any(
            sorted(a) != sorted(b) for a, b in zip(group[::2], group[1::2], strict=True)
        ):
            raise ValueError("Unbalanced displays")
    # Mapping or request swaps leave the multiset of tokens unchanged.
    for group, stride in [(main, 16), (name, 4), (function, 4), (role, 16)]:
        for start in range(0, len(group), stride):
            block = group[start : start + stride]
            for j, t in enumerate(block):
                baseline = block[j & 2] if group is main else block[0]
                if sorted(t) != sorted(baseline):
                    raise ValueError("Role leak through token counts")
    return main, name, function, role
