"""WIGEON. Two ways of asking about the same two-state device.

The order selects closed (0) or open (1) before the finishing operation.
Every validation row is rendered twice, with a single set of potential
observations and targets. Only the training split supplies forced outcomes.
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
        ("grain hatch", "곡물 해치"),
        ("cistern drain", "저수조 배수구"),
        ("pottery kiln", "도자기 가마"),
        ("coal bunker", "석탄 저장고"),
        ("orchard gate", "과수원 대문"),
        ("attic vent", "다락 환기구"),
        ("map drawer", "지도 서랍"),
        ("brass shutter", "황동 덧문"),
    ),
    (
        ("harbor lock", "항만 수문"),
        ("mill sluice", "물레방아 수문"),
        ("garden shed", "정원 창고"),
        ("basement window", "지하실 창문"),
        ("seed hopper", "종자 투입구"),
        ("ski locker", "스키 보관함"),
        ("stove damper", "난로 댐퍼"),
        ("cargo door", "화물칸 문"),
    ),
)
STATES = (("closed", "open"), ("닫힘", "열림"))

# A negative command rules out one state in a binary choice. Identical
# commands have identical field text regardless of their source marker.
ORDERS = (
    (
        (
            ("Leave it {}", "Never leave it {}"),
            ("Make it {}", "Do not make it {}"),
            ("Set the state to {}", "Forbid the state {}"),
            ("It must be {}", "It must not be {}"),
        ),
        (
            ("{} 상태로 설정", "{} 상태 금지"),
            ("{} 요청", "{} 거절"),
            ("{} 지정", "{} 배제"),
            ("{}으로 전환", "{}으로 전환 금지"),
        ),
    ),
    (
        (
            ("The requested position is {}", "The prohibited position is {}"),
            ("The final state should be {}", "The final state cannot be {}"),
            ("The allowed state is {}", "The disallowed state is {}"),
            ("The device should remain {}", "The device cannot remain {}"),
        ),
        (
            ("{}이 요구됨", "{}은 허용 안 됨"),
            ("{}으로 맞출 것", "{}을 피할 것"),
            ("{} 상태가 필요함", "{} 상태는 불가"),
            ("{}으로 정한다", "{}은 제외한다"),
        ),
    ),
)
ENDINGS = (
    (
        (
            (
                "Honor this request.",
                "Do the opposite.",
                "Close in all cases.",
                "Open in all cases.",
            ),
            (
                "Keep that state.",
                "Switch to the other state.",
                "Always close.",
                "Always open.",
            ),
            (
                "Leave the setting as ordered.",
                "Reverse the setting.",
                "Force it closed.",
                "Force it open.",
            ),
            (
                "Follow that choice.",
                "Toggle that choice.",
                "Closed only.",
                "Open only.",
            ),
        ),
        (
            ("요청 이행.", "요청 반대로 처리.", "항상 닫기.", "항상 열기."),
            ("해당 상태 유지.", "다른 상태로 변경.", "무조건 닫기.", "무조건 열기."),
            ("설정대로 처리.", "설정 반전.", "닫힘으로 고정.", "열림으로 고정."),
            ("선택을 따름.", "선택을 뒤집음.", "닫힘만 허용.", "열림만 허용."),
        ),
    ),
    (
        (
            (
                "Carry out the instruction.",
                "Invert the instruction.",
                "Keep it closed regardless.",
                "Keep it open regardless.",
            ),
            (
                "Preserve the requested position.",
                "Use the opposite position.",
                "Override and close.",
                "Override and open.",
            ),
            (
                "Accept the proposed state.",
                "Change to the alternative state.",
                "Closed without exception.",
                "Open without exception.",
            ),
            (
                "Use the chosen setting.",
                "Apply the reverse setting.",
                "Close whatever the command.",
                "Open whatever the command.",
            ),
        ),
        (
            (
                "지시한 대로 작동.",
                "지시와 반대로 작동.",
                "지시와 무관하게 닫기.",
                "지시와 무관하게 열기.",
            ),
            (
                "요청한 상태 그대로.",
                "요청한 상태의 반대.",
                "최종 상태는 닫힘.",
                "최종 상태는 열림.",
            ),
            (
                "제안된 상태를 적용.",
                "반대 상태를 적용.",
                "예외 없이 닫는다.",
                "예외 없이 연다.",
            ),
            (
                "고른 설정을 사용.",
                "고른 설정을 반대로 바꿈.",
                "명령과 관계없이 닫기.",
                "명령과 관계없이 열기.",
            ),
        ),
    ),
)


def command(style, ko, value, negative, unseen=False):
    pattern = ORDERS[unseen][ko][style][negative]
    return pattern.format(STATES[ko][value ^ negative])


def render(split, tool, ko, a, b, c, order, background, negative, *, unseen=False):
    if unseen and not split:
        raise ValueError("Training cannot use held-out wording")
    site = (("Main", "Auxiliary"), ("주", "보조"))[ko][background]
    # The domain is explicit so excluding one state determines the other.
    options = ("Closed or open.", "닫힘 또는 열림.")[ko]
    ctx = site + " " + NAMES[split][tool][ko] + ". " + options
    style = tool % 4
    pair = [
        label + " " + command(style, ko, x, negative, unseen)
        for label, x in (("A", a), ("B", b))
    ]
    return " | ".join(
        (ctx, pair[order], pair[1 - order], ENDINGS[unseen][ko][style][c])
    )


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
    """Expand only the text. The two blocks share all physical row indices."""
    texts = [render(split, *row) for row in rows]
    if split:
        texts.extend(render(split, *row, unseen=True) for row in rows)
    return texts


def build(secret, train, phase):
    t._validate(secret, train, phase)
    split = 0 if train else 1
    key = hmac.digest(secret, b"wigeon/positions/v1/" + bytes([split]), "sha256")
    modes = t._modes(key)
    rates = assign(modes, t._shuffle(key, "disagreement", (1, 6, 10, 15)))
    style = t._layout(key)
    grid = tuple(product((0, 1), (0, 1), range(4)))
    index = t._shuffle(key, "requests", product(range(8), range(16), (0, 1)))
    tools = [tool for tool, _, _ in index]
    history = t._observe(key, tools if train else tools + tools, modes)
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
