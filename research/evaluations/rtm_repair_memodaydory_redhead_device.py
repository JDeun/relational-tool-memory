"""REDHEAD. Four matched descriptions of one left/right decision.

Left is 0 and right is 1. A negative command names the excluded direction.
The word panel changes only direction terms, the order panel only permutes
the command words, and the ending panel changes only the final operation's
wording. All four panels share targets and potential inspection replies.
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
from rtm_repair_memodaydory_pochard_device import (
    paired as reference,
)

NAMES = (
    (
        ("tile robot", "타일 로봇"),
        ("post robot", "우편 로봇"),
        ("film robot", "필름 로봇"),
        ("fruit robot", "과일 로봇"),
        ("bread robot", "빵 로봇"),
        ("rope robot", "밧줄 로봇"),
        ("dye robot", "염료 로봇"),
        ("bolt robot", "볼트 로봇"),
    ),
    (
        ("cable robot", "전선 로봇"),
        ("herb robot", "약초 로봇"),
        ("cloth robot", "옷감 로봇"),
        ("plate robot", "접시 로봇"),
        ("card robot", "카드 로봇"),
        ("pot robot", "화분 로봇"),
        ("brush robot", "솔 로봇"),
        ("peach robot", "복숭아 로봇"),
    ),
)
PANELS = ("familiar", "word", "order", "ending")
DIRECTIONS = (
    (("left", "right"), ("왼쪽", "오른쪽")),
    (("leftward", "rightward"), ("좌측", "우측")),
)

# Each English timing adjunct can precede or follow the complete imperative.
# In Korean the marked object and the adverb can exchange positions.
# No change in punctuation, case or negation is needed for the permutation.
ADVERBS = (
    ("now", "at once", "here", "next"),
    ("지금", "즉시", "여기서", "다음에는"),
)
ORDERS = (
    (
        ("steer the robot {}", "do not steer the robot {}"),
        ("guide the robot {}", "do not guide the robot {}"),
        ("send the robot {}", "do not send the robot {}"),
        ("move the robot {}", "do not move the robot {}"),
    ),
    (
        ("{}으로 돌려라", "{}으로 돌리지 마라"),
        ("{}으로 유도하라", "{}으로 유도하지 마라"),
        ("{}으로 보내라", "{}으로 보내지 마라"),
        ("{}으로 이동시켜라", "{}으로 이동시키지 마라"),
    ),
)
ENDINGS = (
    (
        (
            (
                "Keep this heading.",
                "Reverse this heading.",
                "Lock to the left.",
                "Lock to the right.",
            ),
            (
                "Honor the instruction.",
                "Do the opposite.",
                "Always steer left.",
                "Always steer right.",
            ),
            ("Accept the chosen side.", "Swap sides.", "Left only.", "Right only."),
            (
                "Retain the direction.",
                "Change the direction.",
                "Force a left turn.",
                "Force a right turn.",
            ),
        ),
        (
            (
                "진행 방향 유지.",
                "진행 방향 반전.",
                "왼쪽으로 고정.",
                "오른쪽으로 고정.",
            ),
            (
                "지시를 따름.",
                "지시와 반대로.",
                "항상 왼쪽으로 조향.",
                "항상 오른쪽으로 조향.",
            ),
            ("선택한 쪽으로.", "다른 쪽으로.", "왼쪽만 허용.", "오른쪽만 허용."),
            ("방향 유지.", "방향 변경.", "좌회전 강제.", "우회전 강제."),
        ),
    ),
    (
        (
            (
                "Stay on the indicated side.",
                "Take the other side.",
                "Choose left regardless.",
                "Choose right regardless.",
            ),
            (
                "Apply as instructed.",
                "Invert the instruction.",
                "Left in all cases.",
                "Right in all cases.",
            ),
            (
                "Proceed as requested.",
                "Use the opposite direction.",
                "Override and go left.",
                "Override and go right.",
            ),
            (
                "Keep the selected course.",
                "Switch to the alternative.",
                "Turn left without exception.",
                "Turn right without exception.",
            ),
        ),
        (
            (
                "해당 방향 그대로.",
                "반대 방향으로 전환.",
                "무조건 왼쪽.",
                "무조건 오른쪽.",
            ),
            (
                "지시대로 적용.",
                "지시를 뒤집어 적용.",
                "어떤 경우에도 왼쪽.",
                "어떤 경우에도 오른쪽.",
            ),
            (
                "요청대로 진행.",
                "반대 방향으로 진행.",
                "요청과 무관하게 왼쪽.",
                "요청과 무관하게 오른쪽.",
            ),
            (
                "정한 경로를 유지.",
                "나머지 경로로 전환.",
                "예외 없이 왼쪽으로.",
                "예외 없이 오른쪽으로.",
            ),
        ),
    ),
)


def command(style, ko, value, negative, panel="familiar"):
    if panel not in PANELS:
        raise ValueError("Unknown wording")
    side = DIRECTIONS[panel == "word"][ko][value ^ negative]
    phrase = ORDERS[ko][style][negative].format(side)
    adverb = ADVERBS[ko][style]
    if ko:
        prefix = ("로봇을", adverb) if panel == "order" else (adverb, "로봇을")
        return " ".join((*prefix, phrase))
    return " ".join((phrase, adverb) if panel == "order" else (adverb, phrase))


def render(split, tool, ko, a, b, c, order, background, negative, *, panel="familiar"):
    if not split and panel != "familiar":
        raise ValueError("Training cannot use a held-out panel")
    site = (("Depot", "Workshop"), ("차고", "작업장"))[ko][background]
    options = ("Left or right.", "왼쪽 또는 오른쪽.")[ko]
    ctx = site + " " + NAMES[split][tool][ko] + ". " + options
    style = tool % 4
    pair = [
        label + " " + command(style, ko, value, negative, panel)
        for label, value in (("A", a), ("B", b))
    ]
    ending = ENDINGS[panel == "ending"][ko][style][c]
    return " | ".join((ctx, pair[order], pair[1 - order], ending))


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
    key = hmac.digest(secret, b"redhead/directions/v1/" + bytes([split]), "sha256")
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
