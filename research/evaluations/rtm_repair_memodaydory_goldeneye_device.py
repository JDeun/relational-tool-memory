"""GOLDENEYE. Two ways of asking about the same two-colour signal.

The order selects red (0) or blue (1) before the finishing operation.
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
        ("platform lantern", "승강장 등불"),
        ("tunnel indicator", "터널 표시등"),
        ("canal beacon", "운하 신호등"),
        ("parcel scanner", "소포 판독기"),
        ("loading light", "하역 표시등"),
        ("berth marker", "선석 표지등"),
        ("roof lamp", "옥상 조명"),
        ("hall display", "복도 전광판"),
    ),
    (
        ("cabin light", "객실 조명"),
        ("ridge beacon", "능선 신호등"),
        ("gantry sign", "문형 표지판"),
        ("track indicator", "선로 표시등"),
        ("locker display", "보관함 표시창"),
        ("courtyard lantern", "안뜰 등불"),
        ("pier marker", "잔교 표지등"),
        ("aisle lamp", "통로 조명"),
    ),
)
COLORS = (("red", "blue"), ("빨강", "파랑"))

# Each row is (positive, negative). An exclusion names the opposite colour.
# English places the state last. Korean places the state first. Both wordings
# keep these positions fixed and avoid a terminal punctuation token.
ORDERS = (
    (
        (
            ("Choose {}", "Never choose {}"),
            ("Use {}", "Do not use {}"),
            ("Select {}", "Exclude {}"),
            ("Show {}", "Avoid showing {}"),
        ),
        (
            ("{} 선택", "{} 제외"),
            ("{} 사용", "{} 금지"),
            ("{} 허용", "{} 차단"),
            ("{} 승인", "{} 거부"),
        ),
    ),
    (
        (
            ("Required color is {}", "Forbidden color is {}"),
            ("Target is {}", "Anything but {}"),
            ("Requested color is {}", "Rejected color is {}"),
            ("Assigned signal is {}", "Banned signal is {}"),
        ),
        (
            ("{}은 필수", "{}은 금물"),
            ("{}으로 결정", "{}은 배제"),
            ("{}으로 확정", "{}은 불가"),
            ("{}으로 지정", "{}을 금함"),
        ),
    ),
)
ENDINGS = (
    (
        (
            ("Keep this color.", "Switch colors.", "Always red.", "Always blue."),
            ("Keep the choice.", "Flip the choice.", "Force red.", "Force blue."),
            ("Retain the color.", "Swap colors.", "Lock to red.", "Lock to blue."),
            ("Follow the order.", "Reverse the order.", "Only red.", "Only blue."),
        ),
        (
            ("색 유지.", "색 변경.", "항상 빨강.", "항상 파랑."),
            ("선택 유지.", "선택 반전.", "빨강 강제.", "파랑 강제."),
            ("같은 색.", "다른 색.", "빨강 고정.", "파랑 고정."),
            ("지시대로.", "지시와 반대로.", "빨강만.", "파랑만."),
        ),
    ),
    (
        (
            (
                "Leave the color as requested.",
                "Use the other color.",
                "Red in all cases.",
                "Blue in all cases.",
            ),
            (
                "Stay with this choice.",
                "Go with the opposite choice.",
                "Set red regardless.",
                "Set blue regardless.",
            ),
            (
                "Leave the signal unchanged.",
                "Change to the other signal.",
                "Red without exception.",
                "Blue without exception.",
            ),
            (
                "Apply as given.",
                "Apply the opposite.",
                "Override with red.",
                "Override with blue.",
            ),
        ),
        (
            (
                "요청한 색 그대로.",
                "나머지 색으로 교체.",
                "무조건 빨강.",
                "무조건 파랑.",
            ),
            (
                "고른 대로 진행.",
                "반대쪽 색으로 전환.",
                "요청과 무관하게 빨강.",
                "요청과 무관하게 파랑.",
            ),
            (
                "해당 신호를 유지.",
                "다른 신호로 바꿈.",
                "예외 없이 빨강.",
                "예외 없이 파랑.",
            ),
            ("그대로 적용.", "반대로 적용.", "빨강으로 덮어씀.", "파랑으로 덮어씀."),
        ),
    ),
)


def command(style, ko, value, negative, unseen=False):
    pattern = ORDERS[unseen][ko][style][negative]
    return pattern.format(COLORS[ko][value ^ negative])


def render(split, tool, ko, a, b, c, order, background, negative, *, unseen=False):
    if unseen and not split:
        raise ValueError("Training cannot use held-out wording")
    site = (("Day", "Night"), ("주간", "야간"))[ko][background]
    # The domain is explicit so excluding one colour determines the other.
    options = ("Red or blue.", "빨강 또는 파랑.")[ko]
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
    key = hmac.digest(secret, b"goldeneye/signals/v1/" + bytes([split]), "sha256")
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
