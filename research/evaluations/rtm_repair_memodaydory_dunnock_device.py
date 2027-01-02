"""DUNNOCK. Matched valve commands (0 close, 1 open) with two sensor dependence regimes.

The passive sensor, both command probes and the physical event are
unchanged across regimes. Only the source recheck's error mask differs.
"""

import hmac
from itertools import product

import rtm_repair_memodaydory_pintail_device as protocol
import rtm_repair_memodaydory_tandem_device as t
from rtm_repair_memodaydory_eider_device import _bags, paired
from rtm_repair_memodaydory_pochard_device import (
    assign,
    contrast,
    probes,
    record,
)
from rtm_repair_memodaydory_pochard_device import paired as reference

FORMS = protocol.FORMS
GRID = protocol.GRID
PANELS = protocol.PANELS
noise = protocol.noise
pair_index = protocol.pair_index
mask_from_pairs = protocol.mask_from_pairs


NAMES = (
    (
        ("inlet valve", "유입 밸브"),
        ("tank valve", "탱크 밸브"),
        ("air valve", "공기 밸브"),
        ("feed valve", "공급 밸브"),
        ("pond valve", "연못 밸브"),
        ("hose valve", "호스 밸브"),
        ("pipe valve", "배관 밸브"),
        ("tap valve", "수도 밸브"),
    ),
    (
        ("outlet valve", "유출 밸브"),
        ("pump valve", "펌프 밸브"),
        ("water valve", "급수 밸브"),
        ("drain valve", "배수 밸브"),
        ("pool valve", "수조 밸브"),
        ("spray valve", "분사 밸브"),
        ("filter valve", "필터 밸브"),
        ("line valve", "관로 밸브"),
    ),
)
DIRECTIONS = (
    (("close", "open"), ("닫기", "열기")),
    (("seal", "unseal"), ("폐쇄", "개방")),
)
MARKS = (("day", "night"), ("주간", "야간"))
ENDINGS = (
    (
        (
            ("Keep.", "Flip.", "Close.", "Open."),
            ("As given.", "Opposite.", "Always close.", "Always open."),
            ("Follow.", "Reverse.", "Force closed.", "Force open."),
            ("Unchanged.", "Invert.", "Close only.", "Open only."),
        ),
        (
            ("유지.", "반전.", "닫기.", "열기."),
            ("그대로.", "반대로.", "항상 닫기.", "항상 열기."),
            ("따름.", "뒤집기.", "강제 닫기.", "강제 열기."),
            ("원안대로.", "정반대.", "닫기만.", "열기만."),
        ),
    ),
    (
        (
            ("Obey.", "Do the opposite.", "Shut it.", "Open it."),
            ("As ordered.", "Swap states.", "Must close.", "Must open."),
            ("No change.", "Toggle.", "Lock closed.", "Lock open."),
            ("Apply as is.", "Invert action.", "Close regardless.", "Open regardless."),
        ),
        (
            ("지시대로.", "반대 동작.", "닫아라.", "열어라."),
            ("원안 유지.", "상태 반전.", "무조건 닫기.", "무조건 열기."),
            ("변경 없음.", "반대로 실행.", "닫힘 고정.", "열림 고정."),
            ("명령 이행.", "반대 적용.", "반드시 닫기.", "반드시 열기."),
        ),
    ),
)


def command(
    tool, ko, value, negative, panel="familiar", *, slot=0, background=0, order=0
):
    if panel not in PANELS:
        raise ValueError("Unknown wording")
    actions = DIRECTIONS[panel == "word"][ko]
    swap = int(panel == "order")
    if tool < 4:
        wanted, other = actions[value], actions[1 - value]
        clauses = (
            (f"{wanted} 실행", f"{other} 생략")
            if ko
            else (f"do {wanted}", f"skip {other}")
        )
        lead = negative ^ swap
        return " / ".join((clauses[lead], clauses[1 - lead]))

    # Both schedules are present. Skipping one activates the other.
    marks = MARKS[ko]
    named = background ^ slot
    active = named ^ negative
    lead = order ^ slot ^ swap
    clauses = [
        f"{marks[mark]} {actions[value ^ (mark != active)]}"
        for mark in (lead, 1 - lead)
    ]
    if ko:
        choice = marks[named] + (" 제외" if negative else " 적용")
    else:
        choice = ("skip " if negative else "use ") + marks[named]
    return " / ".join((*clauses, choice))


def render(split, tool, ko, a, b, c, order, background, negative, *, panel="familiar"):
    if not split and panel != "familiar":
        raise ValueError("Training cannot use a held-out panel")
    site = (("Main", "Aux"), ("주", "보조"))[ko][background]
    context = site + " " + NAMES[split][tool][ko]
    pair = [
        "AB"[slot]
        + " "
        + command(
            tool,
            ko,
            value,
            negative,
            panel,
            slot=slot,
            background=background,
            order=order,
        )
        for slot, value in enumerate((a, b))
    ]
    ending = ENDINGS[panel == "ending"][ko][tool % 4][c]
    return " | ".join((context, pair[order], pair[1 - order], ending))


def swap_directions(text, role):
    """Exchange exactly the two valve-action words of one physical command."""
    if role not in (0, 1):
        raise ValueError("Expected physical role 0 or 1")
    fields = text.split(" | ")
    if len(fields) != 4 or {x[:2] for x in fields[1:3]} != {"A ", "B "}:
        raise ValueError("Expected two labelled commands")
    idx = 1 if fields[1][0] == "AB"[role] else 2
    words = fields[idx].split(" ")
    lookup = {
        w: pair[1 - i]
        for panel in DIRECTIONS
        for pair in panel
        for i, w in enumerate(pair)
    }
    dirs = [w for w in words if w in lookup]
    if len(dirs) != 2 or lookup[dirs[0]] != dirs[1]:
        raise ValueError("Expected exactly one matching valve-action pair")
    fields[idx] = " ".join(lookup.get(w, w) for w in words)
    return " | ".join(fields)


def _verify_blocks(tokenizer, prompts, n):
    if n <= 0 or len(prompts) != 5 * n:
        raise ValueError("Expected training and four matched validation blocks")
    reference = []
    for start in range(0, len(prompts), 32):
        texts = prompts[start : start + 32]
        original = _bags(tokenizer, texts)
        for role in (0, 1):
            other = _bags(tokenizer, [swap_directions(text, role) for text in texts])
            for base, alt in zip(original, other, strict=True):
                if (
                    sorted(base[role]) != sorted(alt[role])
                    or base[1 - role] != alt[1 - role]
                    or base[2] != alt[2]
                ):
                    return False
        for i, (a, b, context) in enumerate(original, start):
            if n <= i < 2 * n or 3 * n <= i < 4 * n:
                signature = (sorted(a), sorted(b), context)
                if i < 2 * n:
                    reference.append(signature)
                elif reference[i - 3 * n] != signature:
                    return False
    return True


def verify_bags(tokenizer, prompts):
    """Verify meaning flips in all fields and paired reordering in validation."""
    return _verify_blocks(tokenizer, prompts, 256)


def prompts_for(split, rows):
    """Expand only the text. The four blocks share all physical row indices."""
    panels = PANELS if split else PANELS[:1]
    return [render(split, *row, panel=panel) for panel in panels for row in rows]


def verify_pairs(rows, prompts):
    """Check actual paired text without sharing responses or labels."""
    if len(rows) != len(prompts):
        return False
    groups = {}
    for (tool, ko, a, b, c, *_), text in zip(rows, prompts, strict=True):
        key = tool, ko, pair_index(tool, a, b, c)
        groups.setdefault(key, []).append(text)
    return all(
        len(pair) == 2 and swap_directions(pair[0], tool % 2) == pair[1]
        for (tool, _, _), pair in groups.items()
    )


def error_masks(key, path, tool, source_count):
    """Pair prefixes with a common order are nested, attaining maximum overlap."""
    passive, independent, a, b = (
        noise(key, path + str(k), tool, count)
        for k, count in enumerate((6, source_count, 2, 2))
    )
    # Reusing the passive channel's shuffle path repeats its order. As its
    # count is even, an odd source count splits just one boundary pair.
    shared = noise(key, path + "0", tool, source_count)
    if sum(x * y for x, y in zip(passive, shared, strict=True)) != min(6, source_count):
        raise ArithmeticError("Passive and shared errors are not nested")
    return {
        "signal": list(zip(passive, independent, a, b, strict=True)),
        "shared": list(zip(passive, shared, a, b, strict=True)),
    }


def build(secret, train, phase):
    t._validate(secret, train, phase)
    split = 0 if train else 1
    key = hmac.digest(secret, b"dunnock/valve-pairs/v1/" + bytes([split]), "sha256")
    modes = t._modes(key)
    rates = assign(modes, t._shuffle(key, "disagreement", (1, 6, 10, 15)))
    styles = [t._shuffle(key, f"layout/{j}", FORMS) for j in range(8)]
    index = t._shuffle(key, "requests", product(range(8), range(16), (0, 1)))
    tools = [tool for tool, _, _ in index]
    history = t._observe(key, tools if train else tools * len(PANELS), modes)
    history["audit"] = [
        [record(key, j, m, row) for m, row in enumerate(pair)]
        for j, pair in enumerate(modes)
    ]
    history["paired"] = [
        [paired(key, j, m, count) for m, count in enumerate(pair)]
        for j, pair in enumerate(rates)
    ]
    history["reference"] = [
        [reference(key, j, m, count) for m, count in enumerate(pair)]
        for j, pair in enumerate(rates)
    ]
    rows = []
    extra = None
    if phase == "train":
        extra = {"parts": [], "forced": [], "observed": []}
    if phase in ("probes", "targets"):
        extra = (
            {"signal": [], "shared": []}
            if phase == "probes"
            else {
                "meta": [],
                "modes": modes,
                "disagreements": rates,
                "switch": [],
                "actual": [],
                "interventions": [],
            }
        )
        switches, errors = {}, {}
        for j, pair in enumerate(modes):
            for m, (_, _, weak, _) in enumerate(pair):
                path = f"present/{j}/{m}/"
                switches[j, m] = noise(key, path + "switch", j, 6 if weak else 4)
                if phase == "probes":
                    errors[j, m] = error_masks(key, path, j, rates[j][m])
    for j, i, ko in index:
        a, b, c = GRID[i]
        form = styles[j][pair_index(j, a, b, c)]
        rows.append((j, ko, a, b, c, *form))
        if phase == "train":
            for name, v in zip(
                ("parts", "forced", "observed"),
                t._training(a, b, c, modes[j]),
                strict=True,
            ):
                extra[name].append(v)
        elif phase in ("probes", "targets"):
            now = [r ^ switches[j, m][i] for m, (r, *_) in enumerate(modes[j])]
            if phase == "probes":
                for regime in ("signal", "shared"):
                    extra[regime].append(
                        [
                            probes(a, b, r, errors[j, m][regime][i])
                            for m, r in enumerate(now)
                        ]
                    )
            else:
                extra["meta"].append([j, a, b, c, ko, *form])
                extra["switch"].append([switches[j, m][i] for m in (0, 1)])
                trial = [
                    contrast(a, b, c, r, modes[j][m][1]) for m, r in enumerate(now)
                ]
                extra["actual"].append([y for y, _ in trial])
                extra["interventions"].append([v for _, v in trial])
    prompts = prompts_for(split, rows)
    if len(prompts) != len(history["tools"]) or len(rows) != 256:
        raise ValueError("Unmatched prompts and histories")
    for start in range(0, len(prompts), len(rows)):
        if not verify_pairs(rows, prompts[start : start + len(rows)]):
            raise ValueError("Minimal-pair text mismatch")
    return prompts, history, extra
