"""SCAUP. Distinguish a change of authority from misunderstanding an order.

An instrument runs a separate experiment at the same hidden switch state.
The first two channels test complementary commands. The last two clamp
the source and bypass the final operation. None reads the current answer.
"""

import hmac
from itertools import product

import rtm_repair_memodaydory_tandem_device as t

NAMES = (
    (
        ("garnet fin", "석류석 핀"),
        ("vine ramp", "덩굴 경사판"),
        ("brine float", "염수 부표"),
        ("olive arm", "올리브 지지대"),
        ("moss lift", "이끼 승강대"),
        ("sage strut", "세이지 버팀대"),
        ("umber flap", "갈색 날개판"),
        ("tin riser", "주석 받침대"),
    ),
    (
        ("hazel tilt", "개암 기울임판"),
        ("bamboo sling", "대나무 걸이"),
        ("lake rudder", "호수 방향타"),
        ("beech spindle", "너도밤나무 축"),
        ("pearl float", "진주 부표"),
        ("clay tray", "점토 쟁반"),
        ("lilac gantry", "라일락 문형대"),
        ("birch vane", "자작나무 바람개비"),
    ),
)
ENDINGS = (
    (
        (
            "Keep this height.",
            "Use the other height.",
            "Force the lower level.",
            "Force the upper level.",
        ),
        (
            "지시한 높이를 유지.",
            "반대 높이로 전환.",
            "낮은 위치로 강제.",
            "높은 위치로 강제.",
        ),
    ),
    (
        (
            "Leave that height unchanged.",
            "Switch to the opposite height.",
            "Always use the lower level.",
            "Always use the upper level.",
        ),
        (
            "해당 높이 그대로.",
            "반대 높이로 변경.",
            "항상 낮은 위치.",
            "항상 높은 위치.",
        ),
    ),
)


def command(split, ko, value, negative):
    word = (("lower", "upper"), ("낮은", "높은"))[ko][value ^ negative]
    if ko:
        return (
            ("목표는 " if not split else "요청은 ")
            + word
            + (" 쪽이 아님." if negative else " 쪽임.")
        )
    return (
        ("target is " if not split else "request is ")
        + ("not " if negative else "")
        + "the "
        + word
        + " level."
    )


def render(split, tool, ko, a, b, c, order, background, negative):
    context = (
        (("Quarry", "Dunes"), ("채석장", "모래언덕"))[ko][background]
        + " "
        + NAMES[split][tool][ko]
        + "."
    )
    parts = [
        label + " " + command(split, ko, v, negative)
        for label, v in (("A", a), ("B", b))
    ]
    return " | ".join((context, parts[order], parts[1 - order], ENDINGS[split][ko][c]))


def probes(a, b, role, noise):
    outputs = (
        t._actuate(0, 1, 0, role),
        t._actuate(0, 1, 0, role),
        t._actuate(a, b, 0, 0),
        t._actuate(a, b, 0, 1),
    )
    return [v ^ e for v, e in zip(outputs, noise, strict=True)]


def contrast(a, b, c, role, sign):
    def fire(x, y, r):
        return t._actuate(x, y, c, r) ^ sign

    return fire(a, b, role), [
        fire(a, b, 1 - role),
        fire(1 - a, b, role),
        fire(a, 1 - b, role),
    ]


def record(key, tool, mode, traits):
    role, sign, weak, _ = traits
    path = f"audit/{tool}/{mode}"
    return [
        [t._actuate(0, 1, 0, role) ^ sign, t._actuate(0, 1, 0, role ^ s) ^ sign]
        for s in t._mask(key, path, 6 if weak else 2)
    ]


def build(secret, train, phase):
    t._validate(secret, train, phase)
    split = 0 if train else 1
    key = hmac.digest(secret, b"scaup/levels/v1/" + bytes([split]), "sha256")
    modes = t._modes(key)
    style = t._layout(key)
    grid = tuple(product((0, 1), (0, 1), range(4)))
    index = t._shuffle(key, "requests", product(range(8), range(16), (0, 1)))
    history = t._observe(key, [t0 for t0, _, _ in index], modes)
    history["audit"] = [
        [record(key, j, m, row) for m, row in enumerate(pair)]
        for j, pair in enumerate(modes)
    ]
    prompts = []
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
                "switch": [],
                "actual": [],
                "interventions": [],
            }
        )
        switches, errors = {}, {}
        for j, pair in enumerate(modes):
            for m, (_, _, weak, _) in enumerate(pair):
                path = f"present/{j}/{m}/"
                switches[j, m] = t._mask(key, path + "switch", 6 if weak else 2)
                if phase == "probes":
                    errors[j, m] = list(
                        zip(
                            *(
                                t._mask(key, path + str(k), n)
                                for k, n in enumerate((4, 1, 2, 2))
                            ),
                            strict=True,
                        )
                    )
    for j, i, ko in index:
        a, b, c = grid[i]
        form = t._style(style, modes[j][0], a, b, c)
        prompts.append(render(split, j, ko, a, b, c, *form))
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
    return prompts, history, extra
