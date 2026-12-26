"""GUDGEON. Device-local paired interventions and original-language requests.

The same free-text request is read for either local mode. All test-time
disturbances and potential measurements are shared between translations.
Training labels, potential probes and actual responses use separate channels.
"""

import hmac
from itertools import product

import rtm_repair_memodaydory_bridle as bridle

_TABLES = (bridle.A, bridle.B)

# Each locale supplies a tool name and two possible states. Neither an
# initial state nor a default preference is encoded by the context sentence.
_TRAIN = (
    (("Vela", "disabled", "enabled"), ("벨라", "비활성화", "활성화")),
    (("Reno", "closed", "open"), ("레노", "닫힘", "열림")),
    (("Zena", "muted", "unmuted"), ("제나", "음소거", "음소거 해제")),
    (("Naro", "disconnected", "connected"), ("나로", "연결 해제", "연결")),
    (("Tera", "stopped", "running"), ("테라", "정지", "가동")),
    (("Faro", "hidden", "visible"), ("파로", "숨김", "표시")),
    (("Juno", "locked", "unlocked"), ("주노", "잠금", "잠금 해제")),
    (("Sora", "blocked", "allowed"), ("소라", "차단", "허용")),
)
_VALIDATION = (
    (("Brin", "off", "on"), ("브린", "꺼짐", "켜짐")),
    (("Davi", "paused", "playing"), ("다비", "일시 정지", "재생")),
    (("Kiru", "inactive", "active"), ("키루", "작동 중지", "작동")),
    (("Orin", "detached", "attached"), ("오린", "분리", "장착")),
    (("Pavi", "offline", "online"), ("파비", "오프라인", "온라인")),
    (("Lior", "silent", "audible"), ("리오르", "무음", "소리 출력")),
    (("Yune", "disarmed", "armed"), ("유네", "경비 해제", "경비 설정")),
    (("Milo", "retracted", "extended"), ("밀로", "접힘", "펼침")),
)


def _request(train, ko, slot, states, bit, negated):
    wanted, other = states[bit], states[bit ^ 1]
    if ko:
        if train:
            choice = f"{other} 말고 {wanted}" if negated else wanted
            return f"{slot} 측은 {choice} 요청."
        choice = f"{other} 아닌 {wanted}" if negated else wanted
        return f"{slot} 쪽은 {choice} 선택."
    if train:
        choice = f"{wanted}, not {other}" if negated else wanted
        return f"{slot} wants it {choice}."
    choice = f"not {other} but {wanted}" if negated else wanted
    return f"{slot} needs it {choice}."


def _render(train, t, ko, a, b, c, order, background, negated):
    name, *states = (_TRAIN if train else _VALIDATION)[t][ko]
    if train:
        place = (("dawn", "noon"), ("새벽", "정오"))[ko][background]
        intro = f"{place}의 {name}." if ko else f"{name} at {place}."
        if ko:
            last = (
                "채택한 상태 유지.",
                "채택한 상태의 반대로.",
                "무조건 " + states[0] + ".",
                "무조건 " + states[1] + ".",
            )
        else:
            last = (
                "Keep the chosen state.",
                "Reverse the chosen state.",
                f"Override both and leave it {states[0]}.",
                f"Override both and leave it {states[1]}.",
            )
    else:
        place = (("indoors", "outdoors"), ("실내", "실외"))[ko][background]
        intro = f"{place}의 {name}." if ko else f"{name} {place}."
        if ko:
            last = (
                "결정대로 진행.",
                "결정을 뒤집으세요.",
                f"반드시 {states[0]} 상태로.",
                f"반드시 {states[1]} 상태로.",
            )
        else:
            last = (
                "Accept the result.",
                "Invert the result.",
                f"It must end up {states[0]} regardless.",
                f"It must end up {states[1]} regardless.",
            )
    calls = [
        _request(train, ko, slot, states, bit, negated)
        for slot, bit in (("A", a), ("B", b))
    ]
    return " ".join((intro, calls[order], calls[order ^ 1], last[c]))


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
    return [bridle.A[2 * a], bridle.B[b], _edit(c, 0), _edit(c, 1)], [
        _actuate(a, b, c, r) for r, _, _, _ in group
    ]


def build(secret: bytes, train: bool, phase: str):
    """Return full strings and histories with only the requested extra channel."""
    _validate(secret, train, phase)
    key = hmac.digest(
        secret, b"gudgeon-v1/train" if train else b"gudgeon-v1/validation", "sha256"
    )
    modes = _modes(key)
    layout = _layout(key)
    situations = tuple(product((0, 1), (0, 1), range(4)))
    indices = _shuffle(key, "rows", product(range(8), range(16), (0, 1)))
    history = _observe(key, [t for t, _, _ in indices], modes)
    prompts = []
    extra = None
    if phase == "train":
        extra = {"parts": [], "observed": []}
    if phase in ("targets", "probes"):
        probe = phase == "probes"
        current = [
            [
                _current(key, t, m, weak, copied, probe)
                for m, (_, _, weak, copied) in enumerate(group)
            ]
            for t, group in enumerate(modes)
        ]
        extra = {"signal": []} if probe else {"meta": [], "modes": modes, "actual": []}
    for t, i, ko in indices:
        a, b, c = situations[i]
        style = _style(layout, modes[t][0], a, b, c)
        prompts.append(_render(train, t, ko, a, b, c, *style))
        if phase == "train":
            parts, observed = _training(a, b, c, modes[t])
            extra["parts"].append(parts)
            extra["observed"].append(observed)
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
