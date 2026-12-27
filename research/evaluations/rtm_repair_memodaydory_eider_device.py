"""EIDER. Two matched command grammars and four held-out text panels.

The first four tools use action-direction clauses. The others select or
exclude one of two named routes, then bind routes to directions. All data
generation is local to the device. Text-only direction swaps test token
multisets without requesting or adding outcomes.
"""

import hmac
from itertools import product

import rtm_repair_memodaydory_tandem_device as t
from rtm_repair_memodaydory_pochard_device import (
    assign,
    contrast,
    inspection,
    probes,
    record,
)
from rtm_repair_memodaydory_pochard_device import paired as reference

NAMES = (
    (
        ("kelp skiff", "다시마 보트"),
        ("orchid cutter", "난초 순시선"),
        ("lobster tender", "바닷가재 보급선"),
        ("shell launch", "조개 모터보트"),
        ("coral dinghy", "산호 소형선"),
        ("trout trawler", "송어 저인망선"),
        ("granite barge", "화강암 바지선"),
        ("willow yacht", "버드나무 요트"),
    ),
    (
        ("seagrass tug", "해초 예인선"),
        ("cypress ferry", "편백나무 여객선"),
        ("scallop drifter", "가리비 어선"),
        ("swan cruiser", "백조 유람선"),
        ("conch raft", "소라 뗏목"),
        ("oyster sloop", "굴 범선"),
        ("prawn dory", "새우 낚싯배"),
        ("peony catamaran", "모란 쌍동선"),
    ),
)
PANELS = ("familiar", "word", "order", "ending")
DIRECTIONS = (
    (("left", "right"), ("왼쪽", "오른쪽")),
    (("port", "starboard"), ("좌현", "우현")),
)
COLORS = (("red", "blue"), ("빨강", "파랑"))
ENDINGS = (
    (
        (
            (
                "Keep that course.",
                "Turn the opposite way.",
                "Turn left regardless.",
                "Turn right regardless.",
            ),
            (
                "Sail as directed.",
                "Reverse the choice.",
                "Only turn left.",
                "Only turn right.",
            ),
            (
                "Follow that instruction.",
                "Use the opposite side.",
                "Always turn left.",
                "Always turn right.",
            ),
            (
                "Stay with the choice.",
                "Take the other side.",
                "Override with left.",
                "Override with right.",
            ),
        ),
        (
            (
                "해당 항로 유지.",
                "반대쪽으로 전환.",
                "무조건 왼쪽으로.",
                "무조건 오른쪽으로.",
            ),
            ("지시대로 항해.", "지시와 반대로 항해.", "왼쪽만 허용.", "오른쪽만 허용."),
            (
                "선택한 방향 유지.",
                "선택한 방향 반전.",
                "항상 왼쪽으로.",
                "항상 오른쪽으로.",
            ),
            (
                "해당 지시 적용.",
                "다른 쪽으로 변경.",
                "왼쪽으로 강제.",
                "오른쪽으로 강제.",
            ),
        ),
    ),
    (
        (
            (
                "Hold the indicated course.",
                "Do the reverse.",
                "Left in every case.",
                "Right in every case.",
            ),
            (
                "Keep the given side.",
                "Exchange the sides.",
                "Set course to the left.",
                "Set course to the right.",
            ),
            (
                "Respect the route.",
                "Change to the opposite route.",
                "Force the left route.",
                "Force the right route.",
            ),
            (
                "Keep sailing that way.",
                "Head the other way.",
                "Ignore the command and turn left.",
                "Ignore the command and turn right.",
            ),
        ),
        (
            (
                "지정한 항로를 따름.",
                "반대 항로로 이동.",
                "어느 경우든 왼쪽.",
                "어느 경우든 오른쪽.",
            ),
            (
                "지정한 쪽으로 진행.",
                "반대쪽으로 진행.",
                "왼쪽으로 항로 고정.",
                "오른쪽으로 항로 고정.",
            ),
            (
                "선택한 쪽으로 항해.",
                "선택과 반대쪽으로 항해.",
                "반드시 왼쪽으로.",
                "반드시 오른쪽으로.",
            ),
            (
                "그 방향으로 계속.",
                "그 반대 방향으로 계속.",
                "지시와 무관하게 왼쪽.",
                "지시와 무관하게 오른쪽.",
            ),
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
        use, skip = sides[value], sides[1 - value]
        clauses = (
            (f"{use} 선택", f"{skip} 제외") if ko else (f"use {use}", f"skip {skip}")
        )
        lead = negative ^ swap
        return (" 그리고 " if ko else " and ").join((clauses[lead], clauses[1 - lead]))

    # Before the order-panel swap, selector, first binding, and polarity
    # jointly cover all eight combinations per tool. Complementing both
    # commands leaves these three bits unchanged within the matched pair.
    colors = COLORS[ko]
    named = background ^ slot
    followed = named ^ negative
    lead = order ^ slot ^ swap
    name = colors[named]
    if ko:
        intro = name + " 경로 " + ("제외" if negative else "선택")
    else:
        intro = ("skip " if negative else "follow ") + name
    clauses = []
    for color in (lead, 1 - lead):
        direction = sides[value ^ (color != followed)]
        clauses.append(colors[color] + (" 경로 " if ko else " means ") + direction)
    if ko:
        return " / ".join((intro, *clauses))
    return intro + " where " + " and ".join(clauses)


def render(split, tool, ko, a, b, c, order, background, negative, *, panel="familiar"):
    if not split and panel != "familiar":
        raise ValueError("Training cannot use a held-out panel")
    site = (("Harbor", "Inlet"), ("항구", "만"))[ko][background]
    options = ("Choose one side of the bow.", "뱃머리 기준 한쪽 선택.")[ko]
    context = site + " " + NAMES[split][tool][ko] + ". " + options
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


def _bags(tokenizer, texts):
    """Use exactly capture's field offsets and ID handling. Keep order
    outside A and B too, so cross-boundary token changes fail the audit.
    """
    from rtm_repair_memodaydory_dovekie_capture import tokens

    ids, masks, cost = tokens(tokenizer, texts)
    out = []
    for row, fields, lengths in zip(ids, masks, cost, strict=True):
        n = int(lengths[0])
        a, b = fields[:2, :n]
        seq = row[:n]
        out.append(
            (
                tuple(seq[a].tolist()),
                tuple(seq[b].tolist()),
                tuple(seq[~(a | b)].tolist()),
            )
        )
    return out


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


def adjusted(count, step):
    """Reflect a one-count error inward if it would imply certainty."""
    if count not in (1, 6, 10, 15) or step not in (-1, 1):
        raise ValueError("Unregistered inspection frequency or adjustment")
    candidate = count + step
    return count - step if candidate in (0, 16) else candidate


def paired(key, tool, mode, count):
    """Separate streams for each row of the estimated conditional table.

    The reference table uses POCHARD's paired/ domain. The two histories
    have no shared draws, nor any access to present-day reports or labels.
    """
    root = f"estimate/{tool}/{mode}"
    cases = []
    for role in (0, 1):
        domain = f"{root}/{role}"
        step = t._shuffle(key, domain + "/step", (-1, 1))[0]
        errors = t._mask(key, domain + "/events", adjusted(count, step))
        for change in errors:
            cases.append([t._actuate(0, 1, 0, role), inspection(role, change)])
    return t._shuffle(key, root + "/order", cases)


def prompts_for(split, rows):
    """Expand only the text. The four blocks share all physical row indices."""
    panels = PANELS if split else PANELS[:1]
    return [render(split, *row, panel=panel) for panel in panels for row in rows]


def build(secret, train, phase):
    t._validate(secret, train, phase)
    split = 0 if train else 1
    key = hmac.digest(secret, b"eider/marine-bindings/v1/" + bytes([split]), "sha256")
    modes = t._modes(key)
    rates = assign(modes, t._shuffle(key, "disagreement", (1, 6, 10, 15)))
    style = t._layout(key)
    grid = tuple(product((0, 1), (0, 1), range(4)))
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
                switches[j, m] = t._mask(key, path + "switch", 6 if weak else 4)
                if phase == "probes":
                    errors[j, m] = list(
                        zip(
                            *(
                                t._mask(key, path + str(k), n)
                                for k, n in enumerate((6, rates[j][m], 2, 2))
                            ),
                            strict=True,
                        )
                    )
    for j, i, ko in index:
        a, b, c = grid[i]
        form = t._style(style, modes[j][0], a, b, c)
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
    return prompts, history, extra
