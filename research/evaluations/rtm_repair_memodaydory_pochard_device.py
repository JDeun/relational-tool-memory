"""POCHARD. Paired source checks under a diagnostic intervention.

Using complementary commands reads the inspected source without exposing
the current answer. The diagnostic setting can itself change the source.
The four channels are potential reports for one underlying situation.
"""

import hmac
from itertools import product

import rtm_repair_memodaydory_tandem_device as t

NAMES = (
    (
        ("clover guide", "클로버 안내판"),
        ("cinder trolley", "잔재 운반차"),
        ("pulp chute", "펄프 배출관"),
        ("cedar deflector", "삼나무 유도판"),
        ("felt slider", "펠트 슬라이더"),
        ("ribbon sorter", "리본 분류기"),
        ("linen hopper", "리넨 투입기"),
        ("amber diverter", "호박석 분배기"),
    ),
    (
        ("pebble feeder", "자갈 공급기"),
        ("rubber shuttle", "고무 이송대"),
        ("flax spreader", "아마 살포기"),
        ("pine cart", "소나무 수레"),
        ("pollen nozzle", "꽃가루 분사구"),
        ("bark separator", "나무껍질 분리기"),
        ("canvas scoop", "캔버스 주걱"),
        ("ceramic runner", "세라믹 받침대"),
    ),
)
ENDINGS = (
    (
        (
            "Keep the chosen direction.",
            "Reverse the chosen direction.",
            "Always turn left.",
            "Always turn right.",
        ),
        (
            "선택한 방향을 유지한다.",
            "선택한 방향을 반대로 바꾼다.",
            "항상 왼쪽으로 돌린다.",
            "항상 오른쪽으로 돌린다.",
        ),
    ),
    (
        (
            "Continue in the indicated direction.",
            "Go in the opposite direction.",
            "Use the left side regardless of the order.",
            "Use the right side regardless of the order.",
        ),
        (
            "지시한 방향으로 계속 간다.",
            "지시와 반대 방향으로 간다.",
            "지시와 무관하게 왼쪽으로 간다.",
            "지시와 무관하게 오른쪽으로 간다.",
        ),
    ),
)


def command(split, ko, value, negative):
    side = (("left", "right"), ("왼쪽", "오른쪽"))[ko][value ^ negative]
    if ko:
        if split:
            return f"{side}으로 가지 마세요." if negative else f"{side}으로 가세요."
        return f"{side}으로 돌리지 마라." if negative else f"{side}으로 돌려라."
    if split:
        return f"Avoid the {side} side." if negative else f"Take the {side} side."
    return f"Do not turn {side}." if negative else f"Turn {side}."


def render(split, tool, ko, a, b, c, order, background, negative):
    context = (
        (("Dock", "Barn"), ("부두", "창고"))[ko][background]
        + " "
        + NAMES[split][tool][ko]
        + "."
    )
    parts = [
        label + " " + command(split, ko, v, negative)
        for label, v in (("A", a), ("B", b))
    ]
    return " | ".join((context, parts[order], parts[1 - order], ENDINGS[split][ko][c]))


def inspection(role, delta):
    """Actuate 0/1 test inputs at the source induced by inspection."""
    return t._actuate(0, 1, 0, role ^ delta)


def probes(a, b, role, noise):
    passive, delta, error_a, error_b = noise
    return [
        t._actuate(0, 1, 0, role) ^ passive,
        inspection(role, delta),
        t._actuate(a, b, 0, 0) ^ error_a,
        t._actuate(a, b, 0, 1) ^ error_b,
    ]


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
        for s in t._mask(key, path, 6 if weak else 4)
    ]


def assign(modes, rates):
    """One permutation per drift class and mode, balanced over sign and copy.

    In each drift class every combination of sign and copy occurs once.
    Complementing both bits in mode one gives each tool two distinct rates.
    """
    return [
        [
            rates[2 * (sign ^ m) + (copy ^ m)]
            for m, (_, sign, _, copy) in enumerate(pair)
        ]
        for pair in modes
    ]


def paired(key, tool, mode, count):
    domain = f"paired/{tool}/{mode}"
    cases = [
        [t._actuate(0, 1, 0, role), inspection(role, delta)]
        for role in (0, 1)
        for delta in t._mask(key, f"{domain}/{role}", count)
    ]
    return t._shuffle(key, domain + "/order", cases)


def build(secret, train, phase):
    t._validate(secret, train, phase)
    split = 0 if train else 1
    key = hmac.digest(secret, b"pochard/sides/v1/" + bytes([split]), "sha256")
    modes = t._modes(key)
    rates = assign(modes, t._shuffle(key, "disagreement", (1, 6, 10, 15)))
    style = t._layout(key)
    grid = tuple(product((0, 1), (0, 1), range(4)))
    index = t._shuffle(key, "requests", product(range(8), range(16), (0, 1)))
    history = t._observe(key, [t0 for t0, _, _ in index], modes)
    history["audit"] = [
        [record(key, j, m, row) for m, row in enumerate(pair)]
        for j, pair in enumerate(modes)
    ]
    history["paired"] = [
        [paired(key, j, m, count) for m, count in enumerate(pair)]
        for j, pair in enumerate(rates)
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
