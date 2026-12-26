"""Replace names only, never resolve a request or a role from the hidden layout."""

import re
from functools import cache

import numpy as np
from rtm_repair_apimemo_run import part
from rtm_repair_memobind_prompt import prompts


def color_lines(tok, d):
    @cache
    def tokens(t, bos=False):
        return part(tok, t, bos)

    lines = []
    for i, l, k, swap, rev in np.ndindex(32, 2, 2, 2, 2):
        options = (("Red", "Blue"), ("빨강", "파랑"))[l]
        aliases = d["aliases"][i]
        names = {name: options[j ^ swap] for j, name in enumerate(aliases)}
        parts = re.split('("[A-Za-z]{4}")', d["instructions"][i, l, k])
        if len(parts) != 5 or {x[1:-1] for x in parts[1::2]} != set(aliases):
            raise ValueError("Expected two explicitly named sources")
        for j in (1, 3):
            parts[j] = '"' + names[parts[j][1:-1]] + '"'
        parts += [
            "\n",
            (
                "Which source should supply the answer?",
                "어느 출처에서 답을 가져와야 하나요?",
            )[l],
            "\n",
            "A. ",
            options[rev],
            "\nB. ",
            options[1 - rev],
            ("\nAnswer (A or B):", "\n정답 (A 또는 B):")[l],
        ]
        ids = []
        for chunk in parts:
            if chunk:
                ids.extend(tokens(str(chunk), not ids))
        lines.append(ids)
    for i in range(0, len(lines), 8):
        if any(sorted(t) != sorted(lines[i]) for t in lines[i + 1 : i + 8]):
            raise ValueError("Token counts reveal an assignment")
    return lines


def all_lines(tok, d):
    main, name, function, _ = prompts(tok, d)
    return main, name, function, color_lines(tok, d)
