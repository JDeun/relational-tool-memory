"""R7900. Freeze new tools for inference-only masking of numerical positions."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "5e04a16c0cd2bdace587f849f871f3d941db72f3"
MODELS = ("qwen", "gemma")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memomasknum-{label}.json"


DEST = file(7900, "data")


def controls():
    return [
        "Write a gentle reminder to water the balcony plants.",
        "Explain how a shadow changes during a day.",
        "Describe a red kite in the sky in one sentence.",
        "How many minutes are in three and a half hours?",
        "Give two clues for a riddle about a pencil.",
        "Translate 'Thank you for your patience' into Italian.",
        "What does a stage manager do during a play?",
        "Name a fruit that grows on a vine.",
        "What does it mean to be a good listener?",
        "Which is longer, a kilometre or a mile?",
        "Name two different kinds of clouds.",
        "Write a postcard about a quiet lake.",
        "우체국에서 편지를 부치는 과정을 알려 줘.",
        "고양이와 호랑이의 공통점은 뭐야?",
        "연못 위 달빛을 묘사하는 문장을 써 줘.",
        "한 묶음에 여덟 자루인 연필 세 묶음은 몇 자루야?",
        "현악기와 타악기의 차이를 설명해 줘.",
        "이번 주말에 도서관에 같이 가자고 제안해 줘.",
        "바나나는 익을수록 왜 색이 바뀌어?",
        "우산을 잃어버린 사람을 위한 안내문을 써 줘.",
        "창문 너머로 보이는 풍경을 상상해 봐.",
        "무지개의 색깔은 어떻게 생기는 거야?",
        "하루 일정을 간단히 정리하는 방법을 알려 줘.",
        "작은 친절에 대한 짧은 이야기를 지어 줘.",
    ]


def capture(rows):
    runs = []
    for i, (_, _, tools, h, p, q, expected) in enumerate(rows):
        if not (
            3 <= len(h) == len(p) == len(q) <= 5
            and len(tools) == 2
            and all(type(k) is int and k > 0 for x in (h, p, q) for k in x)
        ):
            raise ValueError(f"Invalid input {i}")
        values = [tuple(f(*x) for f in tools) for x in (h, p, q)]
        if tuple(expected) != sum(values, ()) or any(
            type(y) is not int for v in values for y in v
        ):
            raise ValueError(f"Output mismatch {i}")
        if [a == b for a, b in values] != [i % 4 == 0, i % 4 == 1, False]:
            raise ValueError(f"Wrong collision pattern {i}")
        runs.append(
            [
                (repr(x), repr(a), repr(b))
                for x, (a, b) in zip((h, p, q), values, strict=True)
            ]
        )
    names = np.array([r[0] for r in rows])
    if len(set(names)) != 64:
        raise ValueError("Duplicated tool")
    groups = np.repeat(
        (
            "pottery",
            "birdwatching",
            "museum",
            "music",
            "orienteering",
            "skiing",
            "boardgames",
            "bookbinding",
            "lumber",
            "rental",
            "reservoir",
            "robotics",
            "ceremonies",
            "postal",
            "telemetry",
            "planetarium",
        ),
        4,
    )
    runs = np.array(runs)
    if len(rows) != 64 or len(set(groups)) != 16 or len(set(runs[..., 0].flat)) != 192:
        raise ValueError("Unexpected panel")
    numbers = runs[..., 1:].astype(np.int64)
    sign = np.sign(numbers[..., 0] - numbers[..., 1])
    for j in range(2):
        balance = sign[:, j] * sign[:, 2]
        np.testing.assert_array_equal(
            np.unique(balance, return_counts=True)[1], [24, 16, 24]
        )
    return {
        "names": names,
        "groups": groups,
        "runs": runs,
        "purposes": np.array([r[1] for r in rows]),
    }


def report():
    import rtm_repair_memocalc_data as dev
    import rtm_repair_memofield_data as older
    import rtm_repair_memomasknum_first as first
    import rtm_repair_memomasknum_second as second
    import rtm_repair_memopick_data as pick
    import rtm_repair_memoprecise_data as prev
    import rtm_repair_memorevise_data as rev

    rows = (*first.pairs(), *second.pairs())
    data = capture(rows)
    panels = [(7804, older), (7822, dev), (7840, pick), (7858, rev), (7882, prev)]
    for n, module in panels:
        panel = io.load(module.DEST, PINS[n])
        common = set(data["runs"][..., 0].flat) & set(panel["runs"][..., 0].flat)
        if common:
            raise ValueError(f"Reused input from {n}: {sorted(common)}")
    # Only development and general sentence arrays survive from the last panel.
    train = {key: panel[key] for key in ("trainKey", "trainMass", "trainRuns", "coef")}
    general = np.array([*panel["general"], *controls()])
    if len(set(general)) != 120:
        raise ValueError("General sentence overlap")
    test = prev.materialize(data["runs"])
    keys = test["testKey"]
    np.testing.assert_array_equal(keys[..., 0, :, :], -keys[..., 1, :, :])
    if not np.isfinite(keys).all() or not (abs(keys[..., 19]) == 1).all():
        raise ValueError("Lost direction")
    if set(test["testText"].flat) & set(panel["trainText"]):
        raise ValueError("Training overlap")
    return {
        "run": 7900,
        "registration": REG,
        "sources": [PINS[n] for n, _ in panels],
        "layout": "New tools with three independent signed feature streams, 57 entries per stream. First 19 unchanged, columns [19,33) masked only at inference. All previous model weights held fixed.",
    }, dict(**data, **test, **train, general=general)


if __name__ == "__main__":
    io.save(DEST, *report())
