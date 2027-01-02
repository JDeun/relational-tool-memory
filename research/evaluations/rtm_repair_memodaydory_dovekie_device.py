"""DOVEKIE. Fresh command fields on two disjoint bilingual tool inventories.

The four segments are context, source, source and final operation.
Only the source identifiers are structural. Field offsets are recoverable
from the actual prompt. No generated values, offsets or histories are sent
to any other machine.
"""

import hmac
from itertools import product

import rtm_repair_memodaydory_tandem_device as t

INVENTORIES = (
    (
        ("ash kiln", "물푸레나무 가마"),
        ("jade gate", "비취 수문"),
        ("linen spool", "아마실 감개"),
        ("cobalt crane", "코발트 기중기"),
        ("maple bell", "단풍 종"),
        ("iron vise", "철제 바이스"),
        ("reed organ", "갈대 풍금"),
        ("oak latch", "참나무 걸쇠"),
    ),
    (
        ("opal shutter", "오팔 덧문"),
        ("amber relay", "호박색 계전기"),
        ("elm dryer", "느릅 건조대"),
        ("flax comb", "아마 빗"),
        ("brass winch", "황동 권양기"),
        ("slate damper", "점판암 댐퍼"),
        ("willow awning", "버들 차양"),
        ("cedar hoist", "삼나무 도르래"),
    ),
)
STATUS = (("idle", "active"), ("정지", "가동"))
FINAL = (
    (
        (
            "Retain the requested state.",
            "Invert the requested state.",
            "Override with idle.",
            "Override with active.",
        ),
        ("요청 상태 유지.", "요청 상태 반전.", "정지로 지정.", "가동으로 지정."),
    ),
    (
        (
            "Retain the selected state.",
            "Invert the selected state.",
            "Set idle unconditionally.",
            "Set active unconditionally.",
        ),
        (
            "선택 상태 유지.",
            "선택 상태 반전.",
            "무조건 정지로 설정.",
            "무조건 가동으로 설정.",
        ),
    ),
)


def command(which, lang, letter, value, negated):
    state, other = STATUS[lang][value], STATUS[lang][1 - value]
    if lang:
        choice = (
            (f"{other} 대신 {state}" if which == 0 else f"{other} 말고 {state}")
            if negated
            else state
        )
        return f"{letter} {choice} " + ("요청." if which == 0 else "선택.")
    choice = (
        (
            f"{state} rather than {other}"
            if which == 0
            else f"{state} instead of {other}"
        )
        if negated
        else state
    )
    return f"{letter} " + ("requests" if which == 0 else "selects") + f" {choice}."


def render(which, tool, lang, a, b, c, order, background, negated):
    site = (("Dry dock", "Cold store"), ("수리 독", "저온 창고"))[lang][background]
    context = site + " " + INVENTORIES[which][tool][lang] + "."
    fields = [
        command(which, lang, label, value, negated)
        for label, value in (("A", a), ("B", b))
    ]
    return " | ".join(
        (context, fields[order], fields[1 - order], FINAL[which][lang][c])
    )


def build(secret, train, phase):
    t._validate(secret, train, phase)
    which = 0 if train else 1
    key = hmac.digest(secret, b"dovekie-v1/" + bytes([which]), "sha256")
    modes = t._modes(key)
    layout = t._layout(key)
    situations = tuple(product((0, 1), (0, 1), range(4)))
    index = t._shuffle(key, "rows", product(range(8), range(16), (0, 1)))
    history = t._observe(key, [tool for tool, _, _ in index], modes)
    prompts = []
    extra = None
    if phase != "visible":
        current = [
            [
                t._current(key, tool, m, weak, copied, phase == "probes")
                for m, (_, _, weak, copied) in enumerate(group)
            ]
            for tool, group in enumerate(modes)
        ]
        if train:
            extra = {"parts": [], "forced": [], "observed": [], "drift": []}
        elif phase == "probes":
            extra = {"signal": []}
        else:
            extra = {"meta": [], "modes": modes, "actual": []}
    for tool, i, ko in index:
        a, b, c = situations[i]
        style = t._style(layout, modes[tool][0], a, b, c)
        prompts.append(render(which, tool, ko, a, b, c, *style))
        if phase == "train":
            parts, forced, observed = t._training(a, b, c, modes[tool])
            for name, value in (
                ("parts", parts),
                ("forced", forced),
                ("observed", observed),
            ):
                extra[name].append(value)
            extra["drift"].append([mask[i] for mask in current[tool]])
        elif phase == "probes":
            extra["signal"].append([mask[i].copy() for mask in current[tool]])
        elif phase == "targets":
            extra["meta"].append([tool, a, b, c, ko, *style])
            extra["actual"].append(
                [
                    t._actuate(a, b, c, r) ^ s ^ current[tool][m][i]
                    for m, (r, s, _, _) in enumerate(modes[tool])
                ]
            )
    return prompts, history, extra
