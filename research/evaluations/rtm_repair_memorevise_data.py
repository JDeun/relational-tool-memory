"""R7858. Counterfactual repairs with either record wrong and both time orders."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "1cb2cea3b22945653a2577425c5c80ea35d349ba"
MODELS = ("qwen", "gemma")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memorevise-{label}.json"


DEST = file(7858, "data")


def controls():
    return [
        "A meeting starts at noon and lasts ninety minutes. When does it end?",
        "Which planet has the shortest year?",
        "Suggest a short title for a play about two gardeners.",
        "Why do ants follow each other?",
        "Define a palindrome and give an example.",
        "Rewrite this sentence in the past tense. I sit by the water.",
        "Explain what a bus transfer is to a traveler.",
        "Which weighs more, a kilo of iron or a kilo of sand?",
        "Give two examples of mammals that live in the ocean.",
        "Translate 'She enjoys drawing' into French.",
        "Describe a bird landing on a fence.",
        "What is the missing number in 5, 10, 15, __, 25?",
        "가뭄이 길어지면 강에 어떤 변화가 생길까?",
        "우주에서 소리를 듣기 어려운 이유를 설명해 줘.",
        "기차역에서 쓸 수 있는 영어 문장을 하나 알려줘.",
        "당근과 오이를 넣는 간식 한 가지를 추천해 줘.",
        "직각삼각형에서 가장 긴 변을 뭐라고 부르지?",
        "아홉 명이 세 팀으로 똑같이 나뉘면 한 팀은 몇 명일까?",
        "친구에게 우산을 돌려 달라는 문자를 써 줘.",
        "문장이 자연스럽도록 고쳐 줘. 음악을 눈으로 들었다.",
        "바닷가에서 볼 수 있는 새를 알려 줘.",
        "같은 뜻을 가진 두 단어를 예로 들어 봐.",
        "겨울 밤하늘을 두 문장으로 표현해 줘.",
        "다음 문장을 일본어로 번역해 줘. 창문을 닫아 주세요.",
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
            "freight",
            "irrigation",
            "cutting",
            "inspection",
            "surveying",
            "power",
            "agronomy",
            "roads",
            "printing",
            "cycling",
            "theatre",
            "reading",
            "market",
            "travel",
            "sewing",
            "sports",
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


def materialize(runs):
    import rtm_repair_memopick_data as train

    shape = (64, 2, 2, 2, 2)
    entries = []
    rebuild = [[], []]
    for i, k, h, b, order in np.ndindex(*shape):
        a, c, ask = runs[i, [k, 1 - k, 2]]
        pair = [(a[0], a[h + 1]), (c[0], c[b + 1])]
        entries.append(train.row(pair, ask, order))
        if h != b:
            for j, (record, truth) in enumerate([(a, b), (c, h)]):
                fixed = pair.copy()
                fixed[j] = (record[0], record[truth + 1])
                rebuild[j].append(train.row(fixed, ask, order))
    out = {}
    for field, parts in zip(
        ("testText", "testKey", "support"), zip(*entries, strict=True), strict=True
    ):
        x = np.stack(parts)
        out[field] = x.reshape(*shape, *x.shape[1:])
    for j, name in enumerate(("repaired", "repairedCheck")):
        for key, parts in zip(
            ("Text", "Key", "Counts"), zip(*rebuild[j], strict=True), strict=True
        ):
            a = np.stack(parts)
            r = a.reshape(64, 2, 2, 2, *a.shape[1:])
            if j == 0:
                r = r[:, :, ::-1]
            ref = out["support" if key == "Counts" else "test" + key]
            expected = np.stack([ref[:, :, t, t] for t in range(2)], 2)
            np.testing.assert_array_equal(r, expected)
            if key != "Counts":
                out[name + key] = r.reshape(a.shape)
    return out


def report():
    import rtm_repair_memocalc_data as dev
    import rtm_repair_memofield_data as older
    import rtm_repair_memopick_data as prev
    import rtm_repair_memorevise_first as a
    import rtm_repair_memorevise_second as b

    data = capture((*a.pairs(), *b.pairs()))
    prior = io.load(prev.DEST, PINS[7840])
    history = [prior, io.load(dev.DEST, PINS[7822]), io.load(older.DEST, PINS[7804])]
    for earlier in history:
        if set(data["runs"][..., 0].flat) & set(earlier["runs"][..., 0].flat):
            raise ValueError("Reused input")
    x = materialize(data["runs"])
    if set(x["testText"].flat) & set(prior["trainText"]):
        raise ValueError("Training overlap")
    train = {n: prior[n] for n in ("trainText", "trainKey", "trainMass", "coef")}
    general = np.array([*prior["general"], *controls()])
    if len(set(general)) != 72:
        raise ValueError("General sentence overlap")
    return {
        "run": 7858,
        "registration": REG,
        "sources": [PINS[n] for n in (7804, 7822, 7840)],
        "layout": "Tool, time order, observed earlier version, observed check version, candidate display. Only observed values, query and two alternatives reach the reader. Correct each position separately.",
    }, dict(**data, **x, **train, general=general)


if __name__ == "__main__":
    io.save(DEST, *report())
