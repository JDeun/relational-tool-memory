"""PINTAIL. Matched left and right requests for rotary tools.

A command names both directions, once each. Only the direction words
exchange places in a minimal pair. Star/ring choices always come last.
"""

import hmac
from itertools import product

import rtm_repair_memodaydory_dowitcher_device as protocol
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
        ("camera mount", "카메라 회전대"),
        ("radar dish", "레이더 접시"),
        ("lamp head", "조명 헤드"),
        ("sensor mast", "센서 기둥"),
        ("paint table", "도장 회전대"),
        ("welding jig", "용접 지그"),
        ("display stand", "전시 받침대"),
        ("studio mirror", "촬영용 거울"),
    ),
    (
        ("projector mount", "영사기 회전대"),
        ("radio dish", "통신 접시"),
        ("spray head", "분사 헤드"),
        ("antenna mast", "안테나 기둥"),
        ("assembly table", "조립 회전대"),
        ("drilling jig", "천공 지그"),
        ("sculpture stand", "조각 받침대"),
        ("inspection mirror", "검사용 거울"),
    ),
)
DIRECTIONS = (
    (("left", "right"), ("왼쪽", "오른쪽")),
    (("leftward", "rightward"), ("좌측", "우측")),
)
MARKS = (("star", "ring"), ("별", "고리"))
ENDINGS = (
    (
        (
            ("Keep direction.", "Reverse direction.", "Turn left.", "Turn right."),
            ("As directed.", "Go opposite.", "Always left.", "Always right."),
            ("No change.", "Swap sides.", "Left only.", "Right only."),
            ("Obey.", "Invert.", "Force left.", "Force right."),
        ),
        (
            ("방향 유지.", "방향 반전.", "왼쪽 회전.", "오른쪽 회전."),
            ("지시대로.", "반대로.", "항상 왼쪽.", "항상 오른쪽."),
            ("변경 없음.", "반대편 선택.", "왼쪽만.", "오른쪽만."),
            ("명령 준수.", "지시 뒤집기.", "강제 좌회전.", "강제 우회전."),
        ),
    ),
    (
        (
            (
                "Follow the request.",
                "Choose the opposite.",
                "Set to left.",
                "Set to right.",
            ),
            (
                "Stay on course.",
                "Reverse the rotation.",
                "Left regardless.",
                "Right regardless.",
            ),
            (
                "Retain the turn.",
                "Mirror the turn.",
                "Rotate left only.",
                "Rotate right only.",
            ),
            (
                "Do as told.",
                "Take the other side.",
                "Must turn left.",
                "Must turn right.",
            ),
        ),
        (
            ("요청대로 회전.", "요청과 반대로.", "왼쪽으로 고정.", "오른쪽으로 고정."),
            ("기존 회전대로.", "반대 방향으로.", "무조건 왼쪽.", "무조건 오른쪽."),
            ("그대로 돌기.", "거꾸로 돌기.", "왼쪽으로만 돌기.", "오른쪽으로만 돌기."),
            ("지시를 따름.", "지시와 반대로.", "반드시 좌회전.", "반드시 우회전."),
        ),
    ),
)


def command(
    tool, ko, value, negative, panel="familiar", *, slot=0, background=0, order=0
):
    if panel not in PANELS:
        raise ValueError("Unknown wording")
    sides = DIRECTIONS[panel == "word"][ko]
    swap = int(panel == "order")
    if tool < 4:
        valid, invalid = sides[value], sides[1 - value]
        clauses = (
            (f"{valid} 유효", f"{invalid} 무효")
            if ko
            else (f"valid turn {valid}", f"invalid turn {invalid}")
        )
        lead = negative ^ swap
        return " / ".join((clauses[lead], clauses[1 - lead]))

    marks = MARKS[ko]
    named = background ^ slot
    followed = named ^ negative
    lead = order ^ slot ^ swap
    clauses = []
    for mark in (lead, 1 - lead):
        direction = sides[value ^ (mark != followed)]
        clauses.append(marks[mark] + (" 방향 " if ko else " points ") + direction)
    if ko:
        choice = marks[named] + (" 피하기" if negative else " 따르기")
    else:
        choice = ("avoid " if negative else "follow ") + marks[named]
    return " / ".join((*clauses, choice))


def render(split, tool, ko, a, b, c, order, background, negative, *, panel="familiar"):
    if not split and panel != "familiar":
        raise ValueError("Training cannot use a held-out panel")
    site = (("Indoor", "Outdoor"), ("실내", "실외"))[ko][background]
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
    """Exchange exactly the two direction words of one physical command."""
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
        raise ValueError("Expected exactly one matching direction pair")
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


def build(secret, train, phase):
    t._validate(secret, train, phase)
    split = 0 if train else 1
    key = hmac.digest(secret, b"pintail/rotary-pairs/v1/" + bytes([split]), "sha256")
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
            {"signal": []}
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
                    errors[j, m] = list(
                        zip(
                            *(
                                noise(key, path + str(k), j, n)
                                for k, n in enumerate((6, rates[j][m], 2, 2))
                            ),
                            strict=True,
                        )
                    )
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
                extra["signal"].append(
                    [probes(a, b, r, errors[j, m][i]) for m, r in enumerate(now)]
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
