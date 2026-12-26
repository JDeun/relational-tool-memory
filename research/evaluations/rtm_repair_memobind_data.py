"""R7475. New anonymous programs, source pairs and counterbalanced instructions."""

import numpy as np
import rtm_repair_memolive_data as prior
from rtm_repair_memobind_phrases import TEMPLATES

io, PINS, MODELS, WEIGHTS = prior.io, prior.PINS, prior.MODELS, prior.WEIGHTS
REG = "57cf0086027013f8cb98ebe0d4626b782f5ea3c4"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memobind-{label}.json"


DEST = file(7475, "data")
# item, language, which name is the function, name requested, slip, display
ROWS = np.array(list(np.ndindex(32, 2, 2, 2, 2, 2)))


def sources():
    names = [
        a + b
        for a in ("Mi", "Ta", "Ru", "Se", "Ka", "Vo", "Lo", "Ni")
        for b in ("za", "vi", "lo", "ru", "ka", "mi", "te", "nu")
    ]
    aliases = np.random.default_rng(747501).permutation(names).reshape(32, 2)
    style = np.tile(np.arange(16), 2)
    fmt = ((style % 4) + np.repeat([0, 1], 16)) % 4
    order = ((style // 4) + np.repeat([0, 1], 16)) % 2
    instructions = []
    headers = []
    for i, (a, b) in enumerate(aliases):
        names = (a, b)
        for lang in (0, 1):
            form = TEMPLATES[style[i]][lang]
            if form.count("{use}") != 1 or form.count("{drop}") != 1:
                raise ValueError("Invalid instruction")
            for k in (0, 1):
                instructions.append(form.format(use=names[k], drop=names[1 - k]))
                role = (("function", "printed slip"), ("함수", "전표"))[lang]
                lines = []
                for j in (0, 1):
                    name = '"' + names[k ^ j] + '"'
                    noun = role[j]
                    lines.append(
                        (
                            f"{name} = {noun}",
                            f"{noun} [{name}]",
                            f"{name} ({noun})",
                            f"{noun} → {name}",
                        )[fmt[i]]
                    )
                headers.append(tuple(lines[:: 1 - 2 * order[i]]))
    return {
        "aliases": aliases,
        "styles": style,
        "format": fmt,
        "order": order,
        "instructions": np.array(instructions).reshape(32, 2, 2),
        "headers": np.asarray(headers).reshape(32, 2, 2, 2),
    }


def report():
    from rtm_repair_memobind_numeric import entries as numeric
    from rtm_repair_memobind_text import entries as text

    old = io.load(prior.prior.prior.DEST, PINS[7435])
    prev = io.load(prior.prior.DEST, PINS[7447])
    live = io.load(prior.DEST, PINS[7459])
    fresh = prior.prior.prior.panel(numeric() + text(), old["general"])
    full = prior.prior.split(old, fresh)
    if set(prev["operators"].flat) & set(fresh["operators"].flat) or set(
        prev["runs"][..., 0].flat
    ) & set(fresh["runs"][..., 0].flat):
        raise ValueError("Repeated R7447 operator or argument")
    if (
        len(set(fresh["operators"].flat)) != 64
        or len(set(fresh["runs"][..., 0].flat)) != 96
    ):
        raise ValueError("Nonunique panel")
    del full["general"]
    full.update(sources(), display=ROWS)
    for name in MODELS:
        for key in WEIGHTS:
            full[name + "_" + key] = live[name + "_" + key]
    return {
        "run": 7475,
        "registration": REG,
        "sources": [PINS[n] for n in (7435, 7447, 7459)],
        "layout": "R7435 train only. New 32 pairs, 16 styles repeated across domains. Axes item, language, function alias, requested alias, slip value, answer display. Headers and instructions generated independently.",
    }, full


if __name__ == "__main__":
    io.save(DEST, *report())
