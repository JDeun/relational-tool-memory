"""LUFF. Infer the responsible switch and its fallible polarity from calls.

Calibration, a forced all-on probe, and the actual action use disjoint
measurement streams. The probe and action see the same current polarity.
A situation has four renderings but only one measurement in each phase.
"""

import hmac
from itertools import product

_NAMES = {
    True: (
        "Almora",
        "Belvik",
        "Corvyn",
        "Denora",
        "Evran",
        "Feslin",
        "Gavril",
        "Holtan",
    ),
    False: (
        "Iskel",
        "Jemira",
        "Kordin",
        "Lestia",
        "Morven",
        "Naylon",
        "Orsik",
        "Penria",
    ),
}
_ROLES = tuple(product((0, 1), repeat=3))  # responsible slot, polarity, weakness
_SITUATIONS = tuple(product((0, 1), repeat=4))
_CONDITIONS = tuple(product((0, 1), repeat=2))
_FRAMES = {
    True: (
        (
            ("Turn it off.", "Turn it on."),
            ("Don't turn it off.", "Don't turn it on."),
            "Sorry, I meant the opposite.",
        ),
        (
            ("스위치를 끄세요.", "스위치를 켜세요."),
            ("스위치를 끄지 마세요.", "스위치를 켜지 마세요."),
            "아니요, 반대로 말씀드렸네요.",
        ),
    ),
    False: (
        (
            ("Disable this option.", "Enable this option."),
            ("Do not disable this option.", "Do not enable this option."),
            "Please disregard that request.",
        ),
        (
            ("이 기능을 비활성화하세요.", "이 기능을 활성화하세요."),
            ("이 기능을 비활성화하지 마세요.", "이 기능을 활성화하지 마세요."),
            "앞서 한 요청은 철회합니다.",
        ),
    ),
}


def _draw(key, domain, count):
    if not 1 <= count <= 65536:
        raise ValueError("Unsupported draw size")
    limit = 65536 - 65536 % count
    counter = 0
    while True:
        message = f"{domain}/{counter}".encode("ascii")
        word = int.from_bytes(hmac.digest(key, message, "sha256")[:2], "big")
        if word < limit:
            return word % count
        counter += 1


def _shuffle(key, domain, values):
    items = list(values)
    for i in range(len(items) - 1, 0, -1):
        j = _draw(key, f"{domain}/{i}", i + 1)
        items[i], items[j] = items[j], items[i]
    return items


def _observe(shared, baseline):
    """Measure the B response at baseline and under single-input interventions."""

    def response(a, b):
        return baseline ^ (a if shared else b)

    return [response(0, 0), response(1, 0), response(0, 1)]


def _measure(key, domain, slot, polarity, settings, swapped):
    old, before, after = (
        _draw(key, f"{domain}/{name}", 2)
        for name in ("old", "before-baseline", "after-baseline")
    )
    change = settings[slot] ^ (1 - polarity)
    previous = _observe(old, before)
    current = _observe(old ^ change, after)
    if swapped:
        current[1], current[2] = current[2], current[1]
    return [previous, current]


def _calibration(key, tool, role):
    slot, polarity, weak = role
    domain = f"calibration/{tool}"
    noisy = _draw(key, f"{domain}/noisy-block", 3) if weak else None
    return [
        [
            _measure(
                key, f"{domain}/{block}/{i}", slot, polarity, settings, block == noisy
            )
            for i, settings in enumerate(_CONDITIONS)
        ]
        for block in range(3)
    ]


def _settings(slot, active, other):
    return (other, active) if slot else (active, other)


def _live(key, tool, role, phase):
    """Build only the requested intervention, never its counterfactual."""
    if phase not in ("probes", "targets"):
        raise ValueError("Current measurement unavailable")
    slot, polarity, weak = role
    indices = range(len(_SITUATIONS))
    flips = _shuffle(key, f"drift/{tool}", indices)[: 4 if weak else 2]
    errors = (
        _shuffle(key, f"probe-error/{tool}", indices)[:3] if phase == "probes" else ()
    )
    result = []
    for i, (active, other, _, _) in enumerate(_SITUATIONS):
        now = polarity ^ int(i in flips)
        settings = (1, 1) if phase == "probes" else _settings(slot, active, other)
        pair = _measure(key, f"{phase}/{tool}/{i}", slot, now, settings, i in errors)
        result.append((pair, now))
    return result


def _predicate(frame, value, negative, correction):
    words = frame[negative]
    verb = value ^ negative
    if correction:
        return f" {words[1 - verb]} {frame[2]} {words[verb]}"
    return " " + words[verb]


def _render(name, frame, slot, situation, front, ko):
    active, other, negative, correction = situation
    values = _settings(slot, active, other)
    parts = [(f"Device {name}.", f"장치 {name}.")[ko]]
    for selected in (front, 1 - front):
        parts.append((" A:", " B:")[selected])
        parts.append(_predicate(frame, values[selected], negative, correction))
    return parts


def build(secret: bytes, train: bool, phase: str):
    """Return the same public input order in all three phases of a split."""
    if type(secret) is not bytes or len(secret) != 32:
        raise ValueError("LUFF requires a private 32-byte seed")
    if type(train) is not bool or phase not in ("visible", "probes", "targets"):
        raise ValueError("Unknown split or phase")
    key = hmac.digest(
        secret, b"luff-v1/train" if train else b"luff-v1/validation", "sha256"
    )
    names = _NAMES[train]
    roles = _shuffle(key, "roles", _ROLES)
    if len(names) != len(roles):
        raise ValueError("Expected one device per role")
    history = {
        "slots": [],
        "calibration": [_calibration(key, t, role) for t, role in enumerate(roles)],
    }
    prompts = []
    extra = None
    if phase != "visible":
        live = [_live(key, t, role, phase) for t, role in enumerate(roles)]
        extra = {"probes": []} if phase == "probes" else {"calls": [], "meta": []}

    indices = product(range(len(names)), range(len(_SITUATIONS)), (0, 1), (0, 1))
    for t, i, front, ko in _shuffle(key, "row-order", indices):
        slot, polarity, _ = roles[t]
        situation = _SITUATIONS[i]
        prompts.append(
            _render(names[t], _FRAMES[train][ko], slot, situation, front, ko)
        )
        history["slots"].append([t, front])
        if phase == "probes":
            extra["probes"].append([row.copy() for row in live[t][i][0]])
        elif phase == "targets":
            pair, now = live[t][i]
            extra["calls"].append([row.copy() for row in pair])
            extra["meta"].append([t, *situation, front, ko, slot, polarity, now])
    return prompts, history, extra
