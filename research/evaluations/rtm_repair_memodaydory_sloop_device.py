"""SLOOP. Learn which anonymous setting governs source sharing.

A private split-specific permutation mixes all renderings. Only the scoring
path draws exceptions or measures current behavior. Language and order are
paired renderings of one intervention, never independent observations.
"""

import hmac
from itertools import product

_NAMES = {
    True: (
        "Avelis",
        "Bronteq",
        "Cirmel",
        "Dovren",
        "Elnix",
        "Fravon",
        "Gildra",
        "Hespern",
    ),
    False: (
        "Ilvena",
        "Jorvec",
        "Kyndor",
        "Lomera",
        "Mavrix",
        "Nerith",
        "Osvia",
        "Paldor",
    ),
}
_SITUATIONS = tuple(product((0, 1), repeat=4))
# Each frame contains affirmative and negative forms in verb order
# (retain, change), followed by a correction connector. The negative
# of either verb denotes the other action in this binary device.
_FRAMES = {
    True: (
        (
            ("Keep the setting.", "Change the setting."),
            ("Don't keep the setting.", "Don't change the setting."),
            "Sorry, let me correct that.",
        ),
        (
            ("설정을 유지하세요.", "설정을 변경하세요."),
            ("설정을 유지하지 마세요.", "설정을 변경하지 마세요."),
            "아니, 정정할게요.",
        ),
    ),
    False: (
        (
            ("Leave this value as it is.", "Replace this value."),
            ("Don't leave this value as it is.", "Don't replace this value."),
            "I take that back.",
        ),
        (
            ("기존 값을 그대로 두세요.", "기존 값을 바꾸세요."),
            ("기존 값을 그대로 두지 마세요.", "기존 값을 바꾸지 마세요."),
            "방금 한 말은 취소할게요.",
        ),
    ),
}


def _draw(key, domain, count):
    """Uniform bounded integer, with a separate rejection stream per draw."""
    if not 1 <= count <= 65536:
        raise ValueError("Unsupported draw range")
    stop = 65536 - 65536 % count
    counter = 0
    while True:
        msg = f"{domain}/{counter}".encode("ascii")
        word = int.from_bytes(hmac.digest(key, msg, "sha256")[:2], "big")
        if word < stop:
            return word % count
        counter += 1


def _shuffle(key, domain, values):
    shuffled = list(values)
    for i in range(len(shuffled) - 1, 0, -1):
        j = _draw(key, f"{domain}/{i}", i + 1)
        shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
    return shuffled


def _observe(shared, baseline):
    def response(a, b):
        return baseline ^ (a if shared else b)

    return [response(0, 0), response(1, 0), response(0, 1)]


def _transition(key, domain, source_slot, flips):
    """Both settings can change. Only the source setting governs wiring."""
    old, before, after = (
        _draw(key, f"{domain}/{name}", 2)
        for name in ("old", "before-baseline", "after-baseline")
    )
    live = old ^ flips[source_slot]
    return [_observe(old, before), _observe(live, after)]


def _calibration(key, tool, source_slot):
    domain = f"calibration/{tool}"
    swapped = _draw(key, f"{domain}/swapped", 6)
    slots = []
    for slot in (0, 1):
        trials = []
        for trial in range(3):
            before, after = _transition(
                key, f"{domain}/{slot}/{trial}", source_slot, (1 - slot, slot)
            )
            if slot * 3 + trial == swapped:
                after[1], after[2] = after[2], after[1]
            trials.append([before, after])
        slots.append(trials)
    return slots


def _slot_values(source_slot, change, display):
    return (display, change) if source_slot else (change, display)


def _current(key, tool, source_slot):
    """Measure one intervention per situation. Called only for labeled builds."""
    domain = f"live/{tool}"
    exceptions = _shuffle(key, f"{domain}/exceptions", range(len(_SITUATIONS)))[:2]
    pairs = []
    for index, (change, display, _, _) in enumerate(_SITUATIONS):
        flips = _slot_values(source_slot, change ^ int(index in exceptions), display)
        pairs.append(_transition(key, f"{domain}/{index}", source_slot, flips))
    return pairs


def _predicate(frame, change, negative, correction):
    verb = change ^ negative
    options = frame[negative]
    final = options[verb]
    if correction:
        return f" {options[1 - verb]} {frame[2]} {final}"
    return " " + final


def _render(name, frame, source_slot, situation, front, ko):
    change, display, negative, correction = situation
    values = _slot_values(source_slot, change, display)
    segments = [(f"Tool {name}.", f"도구 {name}.")[ko]]
    for slot in (front, 1 - front):
        segments.append((" A:", " B:")[slot])
        segments.append(_predicate(frame, values[slot], negative, correction))
    return segments


def build(secret: bytes, train: bool, labels: bool):
    """Render one split. The visible payload is independent of the labels flag."""
    if type(secret) is not bytes or len(secret) != 32:
        raise ValueError("SLOOP requires a private 32-byte seed")
    if type(train) is not bool or type(labels) is not bool:
        raise ValueError("Split and labels must be boolean")
    domain = b"sloop-v1/train" if train else b"sloop-v1/validation"
    key = hmac.digest(secret, domain, "sha256")
    names = _NAMES[train]
    source = _shuffle(key, "source", [0, 1] * (len(names) // 2))
    history = {
        "slots": [],
        "calibration": [_calibration(key, t, s) for t, s in enumerate(source)],
    }
    prompts = []
    targets = None
    if labels:
        live = [_current(key, t, s) for t, s in enumerate(source)]
        targets = {"calls": [], "meta": []}

    indices = product(range(len(names)), range(len(_SITUATIONS)), (0, 1), (0, 1))
    for t, i, front, ko in _shuffle(key, "order", indices):
        situation = _SITUATIONS[i]
        prompts.append(
            _render(names[t], _FRAMES[train][ko], source[t], situation, front, ko)
        )
        history["slots"].append([t, front])
        if labels:
            targets["calls"].append([row.copy() for row in live[t][i]])
            targets["meta"].append([t, *situation, front, ko])
    return prompts, history, targets
