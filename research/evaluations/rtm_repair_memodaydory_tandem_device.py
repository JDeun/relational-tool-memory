"""TANDEM. Distinguish role interventions from natural mode observations.

Both translations share a physical event. Training exposes the clean
outcomes forced in A,B order and drift in local mode order. Test-time
signals and targets remain separate from each other and from the text.
"""

import hmac
from itertools import product

import rtm_repair_memodaydory_bridle as bridle

_TABLES = (bridle.A, bridle.B)

_TRAIN = (
    ("laser", "레이저"),
    ("mixer", "혼합기"),
    ("pump", "펌프"),
    ("fan", "송풍기"),
    ("printer", "프린터"),
    ("scanner", "스캐너"),
    ("motor", "모터"),
    ("heater", "히터"),
)
_VALIDATION = (
    ("boiler", "보일러"),
    ("chiller", "냉각기"),
    ("router", "라우터"),
    ("monitor", "모니터"),
    ("filter", "여과기"),
    ("timer", "타이머"),
    ("beacon", "신호등"),
    ("projector", "프로젝터"),
)
_STATES = (("off", "on"), ("꺼짐", "켜짐"))


def _request(train, ko, slot, bit, negated):
    states = _STATES[ko]
    wanted, other = states[bit], states[bit ^ 1]
    if ko:
        if train:
            choice = f"{other} 대신 {wanted}" if negated else wanted
            return f"{slot}는 {choice} 요청."
        choice = f"{other}이 아닌 {wanted}" if negated else wanted
        return f"{slot}는 {choice} 선택."
    if train:
        choice = f"{wanted}, not {other}" if negated else wanted
        return f"{slot} requests {choice}."
    choice = f"{wanted}, never {other}" if negated else wanted
    return f"{slot} selects {choice}."


def _render(train, t, ko, a, b, c, order, background, negated):
    name = (_TRAIN if train else _VALIDATION)[t][ko]
    if train:
        room = (("North", "South"), ("북관", "남관"))[ko][background]
        last = (
            (
                "Keep the request.",
                "Reverse the request.",
                "Always use off.",
                "Always use on.",
            ),
            ("요청대로 유지.", "요청과 반대로.", "항상 꺼짐.", "항상 켜짐."),
        )[ko]
    else:
        room = (("East", "West"), ("동관", "서관"))[ko][background]
        last = (
            (
                "Keep the selection.",
                "Invert the selection.",
                "Force it off.",
                "Force it on.",
            ),
            ("선택대로 진행.", "선택을 반전.", "꺼짐으로 고정.", "켜짐으로 고정."),
        )[ko]
    calls = [_request(train, ko, "A", a, negated), _request(train, ko, "B", b, negated)]
    return " ".join((f"{room} {name}.", calls[order], calls[order ^ 1], last[c]))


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
    traits = _shuffle(key, "traits", product((0, 1), repeat=3))
    return [
        [[r, s, w, copied] for r in _shuffle(key, f"mode/{t}", (0, 1))]
        for t, (s, w, copied) in enumerate(traits)
    ]


def _layout(key):
    # Each index names two situations with opposite clean outputs in both
    # modes. Flip A and B, preserving keep/invert but reversing a forced edit.
    pairs = _shuffle(key, "layout/rows", product((0, 1), range(4)))
    offsets = _shuffle(key, "layout/columns", range(4))
    classes = _shuffle(key, "layout/classes", range(4))
    directions = int.from_bytes(
        hmac.digest(key, b"layout/directions", "sha256")[:2], "big"
    )
    return {pair: i for i, pair in enumerate(pairs)}, offsets, classes, directions


def _style(layout, traits, a, b, c):
    indices, offsets, classes, directions = layout
    _, s, weak, copied = traits
    row = indices[(a ^ b, c ^ a if c >= 2 else c)]
    group = 2 * s + weak
    # Within a row, the four strata receive different complement classes.
    low = classes[(row + offsets[group]) % 4]
    side = (directions >> (4 * group + low)) & 1
    high = (row // 4) ^ side ^ copied
    return high, (low >> 1) ^ high, (low & 1) ^ high


def _signals(d, first, copy_error, fresh):
    return [d ^ first, d ^ (first if copy_error else fresh)]


def _calibration(key, tool, copied):
    rows = (
        [d, *_signals(d, int(i == 0), int(j < 3 * copied), int(k == 0))]
        for d, i, j, k in product((0, 1), range(4), range(4), range(8))
    )
    return _shuffle(key, f"calibration/{tool}", rows)


def _observe(key, tools, modes):
    events, refs = [], []
    for t, group in enumerate(modes):
        histories, calibrations = [], []
        for m, (f, s, weak, _) in enumerate(group):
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
    cal = [_calibration(key, t, group[0][3]) for t, group in enumerate(modes)]
    return {"tools": tools, "events": events, "refs": refs, "cal": cal}


def _mask(key, domain, count):
    return _shuffle(key, domain, [1] * count + [0] * (16 - count))


def _current(key, tool, mode, weak, copied, probe):
    domain = f"current/{tool}/{mode}"
    drift = _mask(key, domain + "/drift", 6 if weak else 1)
    if not probe:
        return drift
    first = _mask(key, domain + "/first", 4)
    copy_error = _mask(key, domain + "/copy", 12 * copied)
    fresh = _mask(key, domain + "/fresh", 2)
    return [
        _signals(*args) for args in zip(drift, first, copy_error, fresh, strict=True)
    ]


def _validate(secret, train, phase):
    if type(secret) is not bytes or len(secret) != 32:
        raise ValueError("Expected a device-local 32-byte seed")
    if type(train) is not bool or phase not in (
        ("visible", "train") if train else ("visible", "probes", "targets")
    ):
        raise ValueError("Invalid split or observation channel")


def _edit(c, state):
    if c < 2:
        return state ^ c
    return c - 2


def _actuate(a, b, c, r):
    return _edit(c, _TABLES[r][2 * a + b])


def _training(a, b, c, group):
    parts = [bridle.A[2 * a], bridle.B[b], _edit(c, 0), _edit(c, 1)]
    # A and B are physical sources, not the tool's randomized mode numbers.
    forced = [_actuate(a, b, c, r) for r in (0, 1)]
    observed = [_actuate(a, b, c, r) for r, _, _, _ in group]
    return parts, forced, observed


def build(secret: bytes, train: bool, phase: str):
    """Build the requested private channel alongside a common visible input."""
    _validate(secret, train, phase)
    domain = b"tandem-v1/train" if train else b"tandem-v1/validation"
    key = hmac.digest(secret, domain, "sha256")
    modes = _modes(key)
    layout = _layout(key)
    situations = tuple(product((0, 1), (0, 1), range(4)))
    indices = _shuffle(key, "rows", product(range(8), range(16), (0, 1)))
    history = _observe(key, [t for t, _, _ in indices], modes)
    prompts = []
    extra = None
    if phase != "visible":
        current = [
            [
                _current(key, t, m, weak, copied, phase == "probes")
                for m, (_, _, weak, copied) in enumerate(group)
            ]
            for t, group in enumerate(modes)
        ]
        if phase == "train":
            extra = {"parts": [], "forced": [], "observed": [], "drift": []}
        elif phase == "probes":
            extra = {"signal": []}
        else:
            extra = {"meta": [], "modes": modes, "actual": []}
    for t, i, ko in indices:
        a, b, c = situations[i]
        style = _style(layout, modes[t][0], a, b, c)
        prompts.append(_render(train, t, ko, a, b, c, *style))
        if phase == "train":
            parts, forced, observed = _training(a, b, c, modes[t])
            extra["parts"].append(parts)
            extra["forced"].append(forced)
            extra["observed"].append(observed)
            extra["drift"].append([mask[i] for mask in current[t]])
        elif phase == "probes":
            extra["signal"].append([mask[i].copy() for mask in current[t]])
        elif phase == "targets":
            extra["meta"].append([t, a, b, c, ko, *style])
            extra["actual"].append(
                [
                    _actuate(a, b, c, r) ^ s ^ current[t][m][i]
                    for m, (r, s, _, _) in enumerate(modes[t])
                ]
            )
    return prompts, history, extra
