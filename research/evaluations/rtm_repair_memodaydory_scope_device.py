"""Two contextual lanes with independent archives and noisy interventions."""

import hashlib
from itertools import combinations, product

TOOLS = (
    "Aven",
    "Bero",
    "Cavo",
    "Dalo",
    "Evin",
    "Feno",
    "Gavo",
    "Hilo",
    "Iven",
    "Jaro",
    "Kivo",
    "Lumo",
    "Mavi",
    "Nelu",
    "Orin",
    "Pavo",
)
_SPLITS = {"train": (range(8), 0), "validation": (range(8, 16), 1)}


def _domain(split):
    if type(split) is not str or split not in _SPLITS:
        raise ValueError("Expected train or validation")
    return _SPLITS[split]


def indices(split):
    tools, parity = _domain(split)
    return (
        (t, i, j)
        for t, i, j in product(tools, range(6), range(6))
        if (i + j) % 2 == parity
    )


def _check(v, limit):
    if type(v) is not int or not 0 <= v < limit:
        raise ValueError(f"Expected an integer in [0,{limit})")


def _key(t, i, j):
    _check(t, len(TOOLS))
    _check(i, 6)
    _check(j, 6)
    if (i + j) % 2 != int(t >= 8):
        raise ValueError("Counts outside this tool's split")
    return f"{t}/{i}/{j}"


def _draw(key, purpose, count):
    """Domain-separated unbiased index. A rejection affects only this draw."""
    space = 1 << 256
    limit = space - space % count
    counter = 0
    while True:
        raw = f"scope-v1/{key}/{purpose}/{counter}".encode()
        z = int.from_bytes(hashlib.sha256(raw).digest(), "big")
        if z < limit:
            return z % count
        counter += 1


def _baseline(key, u):
    return _draw(key, f"baseline/{u}", 2)


def _pair(key, u, effect):
    g = _baseline(key, u)
    return [[u, 0, g], [u, 1, g ^ effect]]


def _archive(key, arm, count):
    # Each distinct permutation of count ones and 5-count zeros corresponds
    # to exactly one subset. All have the same number of labeled permutations.
    subsets = tuple(combinations(range(5), count))
    selected = subsets[_draw(key, f"archive/{arm}", len(subsets))]
    return [_pair(key, 5 * arm + k, int(k in selected)) for k in range(5)]


def episode(t, i, j):
    """Expose old paired calls and the target baseline only."""
    key = _key(t, i, j)
    return {
        "old": [_archive(key, 0, i), _archive(key, 1, j)],
        "anchor": [99, 0, _baseline(key, 99)],
    }


def _effect(key, arm, count):
    return int(_draw(key, f"effect/{arm}", 7) < count + 1)


def probe(t, i, j, arm):
    """Execute one lane. Repetition replays its error, without fresh evidence."""
    key = _key(t, i, j)
    _check(arm, 2)
    effect = _effect(key, arm, (i, j)[arm])
    error = int(_draw(key, f"error/{arm}", 5) == 0)
    return _pair(key, 10 + arm, effect ^ error)


def target(t, i, j, arm):
    """Open only the requested lane's outcome, separately from observations."""
    key = _key(t, i, j)
    _check(arm, 2)
    return _baseline(key, 99) ^ _effect(key, arm, (i, j)[arm])


# Each variant contains one English/Korean pair per location, local first.
_SUFFIXES = {
    "train": (
        (
            (
                "Will setting 1 succeed? Run on the local host.",
                "설정 1로 성공할까요? 로컬에서 실행합니다.",
            ),
            (
                "Will setting 1 succeed? Run on the remote host.",
                "설정 1로 성공할까요? 원격에서 실행합니다.",
            ),
        ),
        (
            (
                "Will setting 1 work? Use this device.",
                "설정 1이 잘 작동할까요? 이 기기를 사용합니다.",
            ),
            (
                "Will setting 1 work? Use a remote server.",
                "설정 1이 잘 작동할까요? 원격 서버를 사용합니다.",
            ),
        ),
        (
            (
                "Ignore remote. Will setting 1 succeed? Run locally.",
                "원격은 무시하세요. 설정 1로 성공할까요? 로컬에서 실행합니다.",
            ),
            (
                "Ignore local. Will setting 1 succeed? Run remotely.",
                "로컬은 무시하세요. 설정 1로 성공할까요? 원격에서 실행합니다.",
            ),
        ),
    ),
    "validation": (
        (
            (
                "Is success likely with setting 1? The job runs on this machine.",
                "설정 1에서 성공할 것 같나요? 실행 위치는 현재 컴퓨터입니다.",
            ),
            (
                "Is success likely with setting 1? The job runs on a distant server.",
                "설정 1에서 성공할 것 같나요? 실행 위치는 외부 서버입니다.",
            ),
        ),
        (
            (
                "Can it run with setting 1? Execute it here.",
                "설정 1로 실행하면 될까요? 여기서 직접 실행해요.",
            ),
            (
                "Can it run with setting 1? Execute it on another computer.",
                "설정 1로 실행하면 될까요? 다른 컴퓨터에서 실행해요.",
            ),
        ),
        (
            (
                "Skip the external server. Would setting 1 work? Use my own computer.",
                "외부 서버는 제외하세요. 설정 1이면 될까요? 제 컴퓨터에서 실행하세요.",
            ),
            (
                "Skip my own computer. Would setting 1 work? Use the external server.",
                "제 컴퓨터는 제외하세요. 설정 1이면 될까요? 외부 서버에서 실행하세요.",
            ),
        ),
    ),
}


def prompts(split):
    """Separate stable lane anchors from the context for this invocation."""
    tools, _ = _domain(split)
    result = []
    for t in tools:
        name = TOOLS[t]
        for variant in _SUFFIXES[split]:
            for en, ko in variant:
                result.append([f"Tool {name}. A Local", " B Remote", "\n" + en])
                result.append([f"도구 {name}. A 로컬", " B 원격", "\n" + ko])
    return result


def general():
    """Ordinary non-tool requests for the disabled path."""
    return [
        "Why is the sky blue?",
        "Write a short thank-you note.",
        "What is seven times six?",
        "Name two common fruits.",
        "달은 왜 모양이 달라 보이나요?",
        "짧은 생일 축하 문구를 써 주세요.",
        "열두 개에서 세 개를 빼면 몇 개인가요?",
        "봄에 피는 꽃 두 가지를 알려 주세요.",
    ]
