"""R7882. Preserve individual values and aligned guesses with independent corrections."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "f65074969e4146c8a15e49bc91a730d1c96d8020"
MODELS = ("qwen", "gemma")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoprecise-{label}.json"


DEST = file(7882, "data")


def controls():
    return [
        "Explain why we have leap years.",
        "Name a vegetable often eaten raw.",
        "If a train travels 80 km each hour, how far does it travel in three hours?",
        "Suggest a headline for a story about a missing hat.",
        "Translate 'The door is open' to Spanish.",
        "How is fog different from rain?",
        "Give an example of a sentence with an adjective.",
        "Write a thank-you note to a music teacher.",
        "Which is bigger, one fifth or one third?",
        "What does the phrase 'time flies' mean?",
        "Where is the Pacific Ocean?",
        "Describe two ways to reuse a glass jar.",
        "네 계절을 봄부터 순서대로 말해 봐.",
        "서울에서 부산까지 기차를 타려면 무엇을 준비할까?",
        "이 문장을 영어로 옮겨 줘. 내 자전거는 빨간색이야.",
        "오렌지 다섯 개 중 두 개를 먹으면 몇 개가 남지?",
        "사과와 배의 공통점을 두 가지 말해 줘.",
        "연필 한 자루를 주제로 짧은 시를 써 줘.",
        "집에서 종이비행기를 만드는 법을 알려 줘.",
        "비가 올 때 무지개를 볼 수 있는 이유는 뭐야?",
        "세탁기에 양말을 넣기 전에 할 일이 있을까?",
        "겨울에 사람들이 두꺼운 옷을 입는 이유를 설명해 줘.",
        "햇빛이 식물에 어떤 영향을 주지?",
        "회의가 미뤄졌다는 내용을 한 문장으로 정중히 써 줘.",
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
            "astronomy",
            "audio",
            "video",
            "food",
            "animation",
            "games",
            "weather",
            "ecology",
            "warehousing",
            "navigation",
            "transit",
            "timetabling",
            "textiles",
            "publishing",
            "horticulture",
            "manufacturing",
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
    import rtm_repair_memoprecise_feature as train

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
    import rtm_repair_memopick_data as pick
    import rtm_repair_memoprecise_feature as f
    import rtm_repair_memoprecise_first as a
    import rtm_repair_memoprecise_second as b
    import rtm_repair_memorevise_data as prev

    data = capture((*a.pairs(), *b.pairs()))
    prior = io.load(prev.DEST, PINS[7858])
    train_runs = io.load(dev.DEST, PINS[7822])["runs"]
    for runs in [
        prior["runs"],
        train_runs,
        io.load(pick.DEST, PINS[7840])["runs"],
        io.load(older.DEST, PINS[7804])["runs"],
    ]:
        if set(data["runs"][..., 0].flat) & set(runs[..., 0].flat):
            raise ValueError("Reused input")
    x = materialize(data["runs"])
    keys = x["testKey"]
    np.testing.assert_array_equal(keys[..., 0, :, :], -keys[..., 1, :, :])
    if not np.isfinite(keys).all() or not (abs(keys[..., 19]) == 1).all():
        raise ValueError("Lost display direction")
    if set(x["testText"].flat) & set(prior["trainText"]):
        raise ValueError("Training overlap")
    train = {n: prior[n] for n in ("trainText", "trainMass", "coef")}
    train["trainRuns"] = train_runs
    train["trainKey"] = f.expand_panel(train_runs, prior["trainKey"])
    # Previous zero-signal examples kept separate from primary evaluation.
    clean = np.arange(1024).reshape(64, 2, 4, 2)[:, :, [0, 3]].ravel()
    blank = (prior["testKey"].reshape(1024, -1) == 0).all(1)
    index = clean[blank[clean]]
    if len(index) != 36:
        raise ValueError("Unexpected diagnostic size")
    diag = {
        "diagIndex": index,
        "diagText": prior["testText"].ravel()[index],
        "diagKey": f.expand_panel(prior["runs"], prior["testKey"])[index],
    }
    general = np.array([*prior["general"], *controls()])
    if len(set(general)) != 96:
        raise ValueError("General sentence overlap")
    return {
        "run": 7882,
        "registration": REG,
        "sources": [PINS[n] for n in (7804, 7822, 7840, 7858)],
        "layout": "Tool, time order, observed earlier version, observed check version, display, channel, feature. Original 19, position 14, transformation 24. Old zero-key diagnostic is separate.",
    }, dict(**data, **x, **train, **diag, general=general)


if __name__ == "__main__":
    io.save(DEST, *report())
