"""SKYLARK. Matched lighting commands with two sensor dependence regimes.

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
        ("hall light", "복도등"),
        ("desk lamp", "책상등"),
        ("cabinet light", "수납장 조명"),
        ("stairs light", "계단등"),
        ("queue display", "대기 안내등"),
        ("stage spotlight", "무대 집중 조명"),
        ("track light", "레일 조명"),
        ("inspection lamp", "검사등"),
    ),
    (
        ("porch light", "현관등"),
        ("reading lamp", "독서등"),
        ("shelf light", "선반 조명"),
        ("path light", "산책로 조명"),
        ("ticket sign", "매표소 안내등"),
        ("gallery spotlight", "전시장 집중 조명"),
        ("ceiling light", "천장 조명"),
        ("work lamp", "작업등"),
    ),
)
DIRECTIONS = (
    (("off", "on"), ("꺼짐", "켜짐")),
    (("dark", "lit"), ("소등", "점등")),
)
MARKS = (("square", "circle"), ("네모", "동그라미"))
ENDINGS = (
    (
        (
            ("Keep setting.", "Invert setting.", "Switch off.", "Switch on."),
            ("As requested.", "Use opposite.", "Always off.", "Always on."),
            ("No change.", "Reverse state.", "Off only.", "On only."),
            ("Obey.", "Invert.", "Force off.", "Force on."),
        ),
        (
            ("설정 유지.", "설정 반전.", "전원 끄기.", "전원 켜기."),
            ("요청대로.", "반대로.", "항상 꺼짐.", "항상 켜짐."),
            ("변경 없음.", "상태 뒤집기.", "꺼짐만.", "켜짐만."),
            ("명령 준수.", "지시 반전.", "강제로 끄기.", "강제로 켜기."),
        ),
    ),
    (
        (
            ("Apply the request.", "Reverse the request.", "Set to off.", "Set to on."),
            (
                "Follow the signal.",
                "Flip the signal.",
                "Off regardless.",
                "On regardless.",
            ),
            (
                "Leave as specified.",
                "Do the opposite.",
                "Turn power off.",
                "Turn power on.",
            ),
            ("Honor the choice.", "Swap the choice.", "Must be off.", "Must be on."),
        ),
        (
            ("지시대로 작동.", "지시와 반대로.", "꺼짐으로 고정.", "켜짐으로 고정."),
            ("신호를 따름.", "신호를 뒤집음.", "무조건 꺼짐.", "무조건 켜짐."),
            ("그대로 적용.", "반대 상태로.", "반드시 끄기.", "반드시 켜기."),
            ("선택대로 실행.", "선택과 반대로.", "전원을 끔.", "전원을 켬."),
        ),
    ),
)


def command(
    tool, ko, value, negative, panel="familiar", *, slot=0, background=0, order=0
):
    if panel not in PANELS:
        raise ValueError("Unknown wording")
    states = DIRECTIONS[panel == "word"][ko]
    swap = int(panel == "order")
    if tool < 4:
        accept, reject = states[value], states[1 - value]
        clauses = (
            (f"{accept} 채택", f"{reject} 기각")
            if ko
            else (f"accept {accept}", f"reject {reject}")
        )
        lead = negative ^ swap
        return " / ".join((clauses[lead], clauses[1 - lead]))

    marks = MARKS[ko]
    named = background ^ slot
    followed = named ^ negative
    lead = order ^ slot ^ swap
    clauses = []
    for mark in (lead, 1 - lead):
        state = states[value ^ (mark != followed)]
        clauses.append(marks[mark] + (" 표시 " if ko else " shows ") + state)
    if ko:
        choice = marks[named] + (" 배제" if negative else " 선택")
    else:
        choice = ("exclude " if negative else "select ") + marks[named]
    return " / ".join((*clauses, choice))


def render(split, tool, ko, a, b, c, order, background, negative, *, panel="familiar"):
    if not split and panel != "familiar":
        raise ValueError("Training cannot use a held-out panel")
    site = (("Front", "Rear"), ("전면", "후면"))[ko][background]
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
    """Exchange exactly the two power-state words of one physical command."""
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
        raise ValueError("Expected exactly one matching power-state pair")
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
    key = hmac.digest(secret, b"skylark/lighting-pairs/v1/" + bytes([split]), "sha256")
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
