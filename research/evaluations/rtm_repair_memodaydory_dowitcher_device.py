"""DOWITCHER. Matched lift commands and paired present-day noise.

Within each tool, match on the other command and the finish. Assign each
of the eight surface styles to a different pair. All outcomes and device
histories remain local, with independent streams for each observation.
"""

import hmac
from itertools import product

import rtm_repair_memodaydory_tandem_device as t
from rtm_repair_memodaydory_eider_device import _bags, paired
from rtm_repair_memodaydory_pochard_device import (
    assign,
    contrast,
    probes,
    record,
)
from rtm_repair_memodaydory_pochard_device import paired as reference

NAMES = (
    (
        ("box lift", "상자 리프트"),
        ("ore hoist", "광석 권양기"),
        ("yard crane", "야적장 기중기"),
        ("car jack", "차량 잭"),
        ("deck lift", "갑판 승강기"),
        ("wire winch", "전선 윈치"),
        ("dock crane", "부두 기중기"),
        ("bag hoist", "자루 권양기"),
    ),
    (
        ("stage lift", "무대 리프트"),
        ("chain hoist", "사슬 권양기"),
        ("tower crane", "타워 기중기"),
        ("rail jack", "선로 잭"),
        ("cargo lift", "화물 승강기"),
        ("rope winch", "밧줄 윈치"),
        ("bridge crane", "교량 기중기"),
        ("drum hoist", "드럼 권양기"),
    ),
)
PANELS = ("familiar", "word", "order", "ending")
DIRECTIONS = (
    (("up", "down"), ("상승", "하강")),
    (("raise", "lower"), ("올림", "내림")),
)
COLORS = (("green", "yellow"), ("초록", "노랑"))
ENDINGS = (
    (
        (
            ("Keep direction.", "Reverse direction.", "Always up.", "Always down."),
            ("Obey.", "Invert.", "Only up.", "Only down."),
            ("As shown.", "Go opposite.", "Force up.", "Force down."),
            ("No change.", "Swap directions.", "Go up.", "Go down."),
        ),
        (
            ("방향 유지.", "방향 반전.", "항상 상승.", "항상 하강."),
            ("그대로.", "반대로.", "상승만.", "하강만."),
            ("지시 준수.", "지시 뒤집기.", "강제 상승.", "강제 하강."),
            ("변경 없음.", "방향 전환.", "위로 고정.", "아래로 고정."),
        ),
    ),
    (
        (
            ("Keep as is.", "Choose the opposite.", "Set to up.", "Set to down."),
            (
                "Follow the signal.",
                "Reverse the signal.",
                "Up regardless.",
                "Down regardless.",
            ),
            (
                "Use as given.",
                "Take the opposite direction.",
                "Move up only.",
                "Move down only.",
            ),
            ("Do as told.", "Flip the direction.", "Must go up.", "Must go down."),
        ),
        (
            ("지시대로 작동.", "반대 방향 작동.", "무조건 상승.", "무조건 하강."),
            ("신호를 따름.", "신호를 반전.", "위로만 이동.", "아래로만 이동."),
            ("원래 방향대로.", "방향 뒤집기.", "상승으로 고정.", "하강으로 고정."),
            ("지시를 따름.", "반대쪽으로 이동.", "반드시 위로.", "반드시 아래로."),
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
        allow, block = sides[value], sides[1 - value]
        clauses = (
            (f"{allow} 허용", f"{block} 차단")
            if ko
            else (f"allow {allow}", f"block {block}")
        )
        lead = negative ^ swap
        return " / ".join((clauses[lead], clauses[1 - lead]))

    colors = COLORS[ko]
    named = background ^ slot
    followed = named ^ negative
    lead = order ^ slot ^ swap
    name = colors[named]
    if ko:
        intro = name + (" 제외" if negative else " 선택")
    else:
        intro = ("avoid " if negative else "pick ") + name
    clauses = []
    for color in (lead, 1 - lead):
        direction = sides[value ^ (color != followed)]
        clauses.append(colors[color] + (" 신호 " if ko else " is ") + direction)
    return " / ".join((intro, *clauses))


def render(split, tool, ko, a, b, c, order, background, negative, *, panel="familiar"):
    if not split and panel != "familiar":
        raise ValueError("Training cannot use a held-out panel")
    site = (("West", "East"), ("서쪽", "동쪽"))[ko][background]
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


GRID = tuple(product((0, 1), (0, 1), range(4)))
FORMS = tuple(product((0, 1), repeat=3))


def pair_index(tool, a, b, c):
    """The flipped command is A on even tools and B on odd tools."""
    return 4 * (a if tool % 2 else b) + c


def mask_from_pairs(tool, count, order, side):
    """Use whole pairs, then at most one member from the next pair."""
    if sorted(order) != list(range(8)) or not 0 <= count <= 16 or side not in (0, 1):
        raise ValueError("Invalid pair allocation")
    n, odd = divmod(count, 2)
    whole = set(order[:n])
    result = []
    for a, b, c in GRID:
        pair = pair_index(tool, a, b, c)
        flipped = b if tool % 2 else a
        result.append(
            int(pair in whole or (odd and pair == order[n] and flipped == side))
        )
    if sum(result) != count:
        raise ArithmeticError("Incorrect number of paired events")
    return result


def noise(key, path, tool, count):
    order = t._shuffle(key, path + "/pairs", range(8))
    side = t._shuffle(key, path + "/side", (0, 1))[0] if count % 2 else 0
    return mask_from_pairs(tool, count, order, side)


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
    key = hmac.digest(secret, b"dowitcher/lift-pairs/v1/" + bytes([split]), "sha256")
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
