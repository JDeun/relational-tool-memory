"""CLEAT. Matched measurements identify a setting under a shared disturbance.

A device's two contexts have identical language but complementary wiring.
Within a context a situation has one current disturbance, one potential
instrument reading and one potential primary reading. Only the requested
current channel is measured. Ordering and translation repeat that observation.
"""

import hmac
from itertools import product

_NAMES = {
    True: (
        "Ardis",
        "Bemira",
        "Caltor",
        "Delsin",
        "Evinor",
        "Falmer",
        "Gresca",
        "Halden",
    ),
    False: (
        "Invero",
        "Jalden",
        "Korsel",
        "Levrin",
        "Merida",
        "Norvik",
        "Ostrel",
        "Pavien",
    ),
}
_ROLES = tuple(product((0, 1), repeat=3))
_CONFIGS = tuple(product((0, 1), repeat=2))
_SITUATIONS = tuple(product((0, 1), repeat=4))
# Within each language the final sentence depends on correction alone.
# Action zero stops operation, action one starts operation.
_FRAMES = {
    True: (
        (
            ("Stop the service.", "Start the service."),
            ("Don't stop the service.", "Don't start the service."),
            (
                "Follow that instruction.",
                "Correction. Do the opposite of what I just asked.",
            ),
        ),
        (
            ("서비스를 중지하세요.", "서비스를 시작하세요."),
            ("서비스를 중지하지 마세요.", "서비스를 시작하지 마세요."),
            ("방금 지시한 대로 하세요.", "정정합니다. 방금 지시한 것과 반대로 하세요."),
        ),
    ),
    False: (
        (
            ("Power it down.", "Power it up."),
            ("Do not power it down.", "Do not power it up."),
            (
                "Carry out my request as stated.",
                "I changed my mind. Reverse my request.",
            ),
        ),
        (
            ("전원을 끄세요.", "전원을 켜세요."),
            ("전원을 끄지 마세요.", "전원을 켜지 마세요."),
            (
                "제 요청을 그대로 실행해 주세요.",
                "마음이 바뀌었어요. 제 요청과 반대로 해 주세요.",
            ),
        ),
    ),
}


def _draw(key, domain, count):
    if not 1 <= count <= 65536:
        raise ValueError("Invalid draw range")
    limit = 65536 - 65536 % count
    counter = 0
    while True:
        msg = f"{domain}/{counter}".encode("ascii")
        word = int.from_bytes(hmac.digest(key, msg, "sha256")[:2], "big")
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
    def response(a, b):
        return baseline ^ (a if shared else b)

    return [response(0, 0), response(1, 0), response(0, 1)]


def _measure(key, domain, change):
    old, before, after = (
        _draw(key, f"{domain}/{field}", 2)
        for field in ("old", "before-baseline", "after-baseline")
    )
    return [_observe(old, before), _observe(old ^ change, after)]


def _primary(key, domain, role, settings, u):
    slot, polarity, _ = role
    change = settings[slot] ^ (1 - polarity) ^ u
    return _measure(key, f"{domain}/primary", change)


def _reference(key, domain, u, error):
    # This instrument has no access to the switch settings or device role.
    return _measure(key, f"{domain}/instrument", u ^ error)


def _paired(key, domain, role, settings, u, error):
    return [
        _primary(key, domain, role, settings, u),
        _reference(key, domain, u, error),
    ]


def _calibration(key, context, role):
    settings = []
    for j, config in enumerate(_CONFIGS):
        domain = f"setting/{context}/{j}"
        pairs = []
        for u in (0, 1):
            noisy = _draw(key, f"{domain}/noise/{u}", 3)
            for i in range(3):
                pairs.append(
                    _paired(
                        key, f"{domain}/rep/{u}/{i}", role, config, u, int(i == noisy)
                    )
                )
        settings.append(_shuffle(key, f"{domain}/pair-order", pairs))
    return settings


def _disturbances(key, domain, weak, size):
    return set(_shuffle(key, f"{domain}/disturbance", range(size))[: 6 if weak else 2])


def _errors(key, domain, size):
    return set(_shuffle(key, f"{domain}/noise", range(size))[:4])


def _audit(key, context, role):
    domain = f"audit/{context}"
    disturbed = _disturbances(key, domain, role[2], 16)
    noisy = _errors(key, domain, 16)
    return [
        _paired(
            key,
            f"{domain}/trial/{i}",
            role,
            (0, 0),
            int(i in disturbed),
            int(i in noisy),
        )
        for i in range(16)
    ]


def _current(key, context, role, phase):
    if phase not in ("probes", "targets"):
        raise ValueError("Current measurements are sealed")
    domain = f"current/{context}"
    size = len(_SITUATIONS)
    disturbed = _disturbances(key, domain, role[2], size)
    if phase == "probes":
        noisy = _errors(key, domain, size)
        return [
            _reference(key, f"{domain}/trial/{i}", int(i in disturbed), int(i in noisy))
            for i in range(size)
        ]
    result = []
    for i, situation in enumerate(_SITUATIONS):
        u = int(i in disturbed)
        calls = _primary(key, f"{domain}/trial/{i}", role, situation[:2], u)
        result.append((calls, role[1] ^ u))
    return result


def _roles(key):
    roles = []
    for role in _shuffle(key, "mode-zero", _ROLES):
        roles.extend((role, tuple(1 - bit for bit in role)))
    return roles


def _predicate(frame, intended, negative, correction):
    verb = intended ^ negative ^ correction
    return f" {frame[negative][verb]} {frame[2][correction]}"


def _render(name, frame, situation, front, ko):
    a, b, negative, correction = situation
    parts = [(f"Device {name}.", f"장치 {name}.")[ko]]
    for slot in (front, 1 - front):
        parts.append((" A:", " B:")[slot])
        parts.append(_predicate(frame, (a, b)[slot], negative, correction))
    return parts


def build(secret: bytes, train: bool, phase: str):
    """Materialize the public channels and, optionally, one sealed channel."""
    if type(secret) is not bytes or len(secret) != 32:
        raise ValueError("CLEAT requires a private 32-byte seed")
    if type(train) is not bool or phase not in ("visible", "targets", "probes"):
        raise ValueError("Unknown split or phase")
    domain = b"cleat-v1/train" if train else b"cleat-v1/validation"
    key = hmac.digest(secret, domain, "sha256")
    names = _NAMES[train]
    roles = _roles(key)
    if len(roles) != 2 * len(names):
        raise ValueError("Two contexts required per device")
    prompts = []
    history = {
        "slots": [],
        "calibration": [_calibration(key, t, role) for t, role in enumerate(roles)],
        "audit": [_audit(key, t, role) for t, role in enumerate(roles)],
    }
    extra = None
    if phase != "visible":
        current = [_current(key, t, role, phase) for t, role in enumerate(roles)]
        extra = {"probes": []} if phase == "probes" else {"calls": [], "meta": []}

    indices = product(range(len(roles)), range(len(_SITUATIONS)), (0, 1), (0, 1))
    for t, i, front, ko in _shuffle(key, "row-order", indices):
        situation = _SITUATIONS[i]
        prompts.append(_render(names[t // 2], _FRAMES[train][ko], situation, front, ko))
        history["slots"].append([t, front])
        if phase == "probes":
            extra["probes"].append([row.copy() for row in current[t][i]])
        elif phase == "targets":
            slot, polarity, _ = roles[t]
            calls, now = current[t][i]
            extra["calls"].append([row.copy() for row in calls])
            extra["meta"].append(
                [
                    t,
                    situation[slot],
                    situation[1 - slot],
                    situation[2],
                    situation[3],
                    front,
                    ko,
                    slot,
                    polarity,
                    now,
                ]
            )
    return prompts, history, extra
