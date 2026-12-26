"""MIZZEN. Device-local interventions with separate training and scoring channels.

Each condition has one disturbance and probe potential, shared across both
renderings. The generator never includes command bits in visible history.
"""

import hmac
from itertools import product

import rtm_repair_memodaydory_bridle as bridle

_TABLES = (*bridle.KNOWN, bridle.OR)
_NAMES = {
    True: (
        ("Miren", "미렌"),
        ("Davon", "다본"),
        ("Talis", "탈리스"),
        ("Korin", "코린"),
    ),
    False: (("Seran", "세란"), ("Avel", "아벨"), ("Rovel", "로벨"), ("Ludin", "루딘")),
}
# For each language: plain command by action, negated command by action,
# then a separate instruction to keep or reverse the requested action.
_FRAMES = {
    True: (
        (
            ("Disable the switch.", "Enable the switch."),
            ("Do not disable the switch.", "Do not enable the switch."),
            (
                "Follow that instruction.",
                "Correction. Do the opposite of that instruction.",
            ),
        ),
        (
            ("스위치를 비활성화하세요.", "스위치를 활성화하세요."),
            ("스위치를 비활성화하지 마세요.", "스위치를 활성화하지 마세요."),
            ("방금 지시한 대로 하세요.", "정정합니다. 방금 지시한 것과 반대로 하세요."),
        ),
    ),
    False: (
        (
            ("Turn the switch off.", "Turn the switch on."),
            ("Don't turn the switch off.", "Don't turn the switch on."),
            (
                "Carry out my request as stated.",
                "I changed my mind. Reverse my request.",
            ),
        ),
        (
            ("스위치를 끄세요.", "스위치를 켜세요."),
            ("스위치를 끄지 마세요.", "스위치를 켜지 마세요."),
            (
                "제 요청을 그대로 실행해 주세요.",
                "마음이 바뀌었어요. 제 요청과 반대로 해 주세요.",
            ),
        ),
    ),
}


def _shuffle(key, domain, values):
    """Reproducible permutation, scoped to one independent experimental factor."""
    out = list(values)
    for i in range(len(out) - 1, 0, -1):
        n = i + 1
        limit = (1 << 64) - ((1 << 64) % n)
        count = 0
        while True:
            tag = f"{domain}/{i}/{count}".encode("ascii")
            word = int.from_bytes(hmac.digest(key, tag, "sha256")[:8], "big")
            if word < limit:
                j = word % n
                break
            count += 1
        out[i], out[j] = out[j], out[i]
    return out


def _modes(key):
    # Cross sign and strength by function before permuting local mode names.
    traits = [_shuffle(key, f"traits/{f}", product((0, 1), repeat=2)) for f in range(5)]
    return [
        [[f, *traits[f][tool]] for f in _shuffle(key, f"mode/{tool}", range(5))]
        for tool in range(4)
    ]


def _observe(key, tools, modes):
    events, refs = [], []
    for t, group in enumerate(modes):
        histories, calibrations = [], []
        for m, (f, s, weak) in enumerate(group):
            domain = f"history/{t}/{m}"
            inverted = _shuffle(key, domain + "/direction", (0, 1))[0]
            measurements = []
            for j in range(4):
                paired = bridle.intervene(
                    _TABLES[f], s, 6 if weak else 1, inverted, (j,)
                )
                measurements.extend(
                    map(list, _shuffle(key, f"{domain}/pairs/{j}", paired))
                )
            histories.append(measurements)
            ref = _shuffle(key, domain + "/reference", bridle.calibrate(inverted))
            calibrations.append(list(map(list, ref)))
        events.append(histories)
        refs.append(calibrations)
    return {"tools": tools, "events": events, "refs": refs}


def _piece(train, t, ko, slot, bit, neg, fix):
    name = _NAMES[train][t][ko]
    frame = _FRAMES[train][ko]
    return [
        (f"Device {name}.", f"장치 {name}.")[ko],
        (" A:", " B:")[slot],
        " " + frame[neg][bit ^ neg ^ fix],
        " " + frame[2][fix],
    ]


def _unary(verb, neg, fix):
    """Binary actuator with deterministic negation and correction operations."""
    state = verb
    if neg:
        state = 1 - state
    if fix:
        state = 1 - state
    return state


def _training(row, group):
    _, a, b, na, fa, nb, fb, _ = row
    x = _unary(a ^ na ^ fa, na, fa)
    y = _unary(b ^ nb ^ fb, nb, fb)
    return [x, y], [_TABLES[f][2 * x + y] if f != 4 else -1 for f, _, _ in group]


def _mask(key, domain, count):
    return _shuffle(key, domain, [1] * count + [0] * (64 - count))


def _current(key, tool, mode, weak, probe):
    domain = f"current/{tool}/{mode}"
    drift = _mask(key, domain + "/drift", 24 if weak else 4)
    if not probe:
        return drift
    errors = _mask(key, domain + "/reference", 16)
    return [d ^ e for d, e in zip(drift, errors, strict=True)]


def _validate(secret, train, phase):
    if type(secret) is not bytes or len(secret) != 32:
        raise ValueError("Expected a device-local 32-byte seed")
    if type(train) is not bool or phase not in (
        ("visible", "train") if train else ("visible", "probes", "targets")
    ):
        raise ValueError("Invalid split or observation channel")


def build(secret: bytes, train: bool, phase: str):
    """Return two independent command pieces per row and only the named channel."""
    _validate(secret, train, phase)
    domain = b"mizzen-v1/train" if train else b"mizzen-v1/validation"
    key = hmac.digest(secret, domain, "sha256")
    modes = _modes(key)
    situations = tuple(product((0, 1), repeat=6))
    indices = _shuffle(key, "rows", product(range(4), range(64), (0, 1)))
    history = _observe(key, [t for t, _, _ in indices], modes)
    prompts = []
    extra = None
    if phase == "train":
        extra = {"unary": [], "observed": []}
    if phase in ("targets", "probes"):
        probe = phase == "probes"
        current = [
            [_current(key, t, m, weak, probe) for m, (_, _, weak) in enumerate(group)]
            for t, group in enumerate(modes)
        ]
        extra = {"signal": []} if probe else {"meta": [], "modes": modes, "actual": []}
    for t, i, ko in indices:
        a, b, na, fa, nb, fb = situations[i]
        prompts.append(
            [_piece(train, t, ko, 0, a, na, fa), _piece(train, t, ko, 1, b, nb, fb)]
        )
        if phase == "train":
            unary, observed = _training([t, a, b, na, fa, nb, fb, ko], modes[t])
            extra["unary"].append(unary)
            extra["observed"].append(observed)
        elif phase == "probes":
            extra["signal"].append([mask[i] for mask in current[t]])
        elif phase == "targets":
            extra["meta"].append([t, a, b, na, fa, nb, fb, ko])
            extra["actual"].append(
                [
                    _TABLES[f][2 * a + b] ^ s ^ current[t][m][i]
                    for m, (f, s, _) in enumerate(modes[t])
                ]
            )
    return prompts, history, extra
