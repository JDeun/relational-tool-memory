"""R7840. Independent integer tools, observation weighting and precommitted probes."""

import json

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

MODELS = ("qwen", "gemma")
REG = "49d370cc8cc0dc82efd7c0d0d51924c83f65ee0a"
BEFORE = "c58e31e604fa2a144a250b719b089723e4ebd55b0a6f5a416d7e016edd10655c"
DECISION = "8b75f31db910706e682e33039e44e35c315e02ec"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopick-{label}.json"


DEST = file(7840, "data")


def controls():
    return [
        "Sort 17, 3 and 9 in descending order.",
        "What does 'twice the length' mean?",
        "List three questions a museum guide could ask.",
        "How do raindrops become hail?",
        "Choose a clearer word for 'commence'.",
        "A recipe serves six. What fraction feeds two?",
        "Sketch a quiet afternoon in the mountains.",
        "How would you test a kitchen timer?",
        "Describe a chessboard to a beginner.",
        "Translate 'the market is closed' into Korean.",
        "Two trains arrive at 2 and 5. How far apart are they?",
        "Answer with a color you see in autumn.",
        "버스가 15분 간격으로 와. 한 시간 동안 몇 번 올까?",
        "종이가 젖으면 왜 울퉁불퉁해질까?",
        "봄 소풍 준비물을 세 가지만 골라 줘.",
        "다음 세 수를 작은 순서로 적어 줘. 12, 9, 20",
        "손님에게 내일 다시 오시라고 정중하게 말해 줘.",
        "시계의 긴 바늘은 무엇을 알려 주지?",
        "두 배로 늘리면 48이 되는 수는?",
        "달빛이 비치는 연못을 한 문장으로 묘사해 줘.",
        "‘다음 역에서 만나요’를 영어로 옮겨 줘.",
        "사진첩을 연도별로 정리할 때 어디서 시작하면 좋을까?",
        "도서관과 서점의 공통점은?",
        "비행기에 타기 전 창가에서 볼 수 있는 것은?",
    ]


def capture(rows, schedule):
    runs = []
    groups = []
    for i, (name, purpose, fn, h, u, v, q, expected) in enumerate(rows):
        points = (h, u, v, q)
        if len({len(x) for x in points}) != 1 or not all(
            2 <= len(x) <= 5 and all(type(t) is int and t > 0 for t in x)
            for x in points
        ):
            raise ValueError(f"Invalid numeric inputs {i}")
        observed = [tuple(f(*x) for f in fn) for x in points]
        if sum(observed, ()) != expected or not all(
            type(y) is int for pair in observed for y in pair
        ):
            raise ValueError(f"Bad hand values {i}")
        same = [a == b for a, b in observed]
        ambiguous = i % 4 < 2
        if same[0] != ambiguous or sum(same[1:3]) != int(ambiguous) or same[3]:
            raise ValueError(f"Invalid ambiguity {i}")
        if not ambiguous:
            reverse = (expected[0] - expected[1]) * (expected[6] - expected[7]) < 0
            if reverse != (i % 4 == 2):
                raise ValueError(f"Wrong ordering {i}")
        record = [
            (repr(x), repr(a), repr(b))
            for x, (a, b) in zip(points, observed, strict=True)
        ]
        for k, plan in enumerate(schedule[i]):
            if (
                plan["observed"] != [record[0][0], record[0][k + 1]]
                or plan["question"] != list(record[3])
                or plan["probes"] != [repr(u), repr(v)]
            ):
                raise ValueError("Changed observations")
        runs.append(record)
        groups.append(name)
    if (
        len(rows) != 64
        or len(set(groups)) != 16
        or not (np.array(groups).reshape(16, 4) == np.array(groups)[::4, None]).all()
    ):
        raise ValueError("Expected 16 families")
    runs = np.asarray(runs)
    if len(set(runs[..., 0].flat)) != 256:
        raise ValueError("Input reused")
    return {
        "runs": runs,
        "groups": np.array(groups),
        "purposes": np.array([x[1] for x in rows]),
        "choice": np.array([[j["choice"] for j in row] for row in schedule], np.int8),
    }


def mass(h, b, display):
    return [
        0.5
        * (0.75 if h == (label ^ display) else 0.25)
        * (0.90 if b == (label ^ display) else 0.10)
        for label in range(2)
    ]


def row(observations, query, display):
    import rtm_repair_memocalc_feature as f

    one, two = observations
    x, a, b = query
    if display:
        a, b = b, a
    opts = [f.observe(x, c) for c in (a, b)]
    old, new = [f.observe(*entry) for entry in observations]
    key, support = map(
        np.stack,
        zip(*(f.evidence(e, opts) for e in [[old], [new], [old, new]]), strict=True),
    )
    prompt = f"Predict this tool's output. An earlier result may be outdated.\nEarlier: {one[0]} -> {one[1]}\nCheck: {two[0]} -> {two[1]}\nNow: {x} -> ?\nA: {a}\nB: {b}\nAnswer:"
    return prompt, key, support


def materialize(runs, training):
    entries = []
    weights = []
    repairs = []
    shape = (64, 2, 2, 2, 2)
    for i, k, h, b, display in np.ndindex(*shape):
        t = runs[i]
        earlier, newer = (t[k], t[1 - k]) if training else (t[0], t[1 + k])
        records = [(earlier[0], earlier[1 + h]), (newer[0], newer[1 + b])]
        entries.append(row(records, t[-1], display))
        if training:
            weights.append(mass(h, b, display))
        elif h != b:
            records[0] = (earlier[0], earlier[1 + b])
            repairs.append(row(records, t[-1], display))
    text, key, support = map(np.stack, zip(*entries, strict=True))
    np.testing.assert_allclose(key[::2], -key[1::2], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(support[::2], support[1::2, ..., ::-1])
    if training:
        return {"trainText": text, "trainKey": key, "trainMass": np.array(weights)}
    clean = np.array([h == b for i, k, h, b, display in np.ndindex(*shape)])
    # Repairs occur in order (wrong h=0,b=1), (wrong h=1,b=0);
    # reverse the implementation axis to match the clean pair order.
    fixed = []
    for parts, original in zip(
        zip(*repairs, strict=True), (text, key, support), strict=True
    ):
        a = np.stack(parts)
        y = a.reshape(64, 2, 2, 2, *a.shape[1:])[:, :, ::-1].reshape(a.shape)
        np.testing.assert_array_equal(y, original[clean])
        fixed.append(y)
    return {
        "testText": text.reshape(shape),
        "testKey": key.reshape(*shape, 3, 19),
        "support": support.reshape(*shape, 3, 3, 2),
        "repairedText": fixed[0],
        "repairedKey": fixed[1],
    }


def report():
    import rtm_repair_memocalc_data as dev
    import rtm_repair_memofield_data as earlier
    import rtm_repair_memopick_choice as pre

    if io.sha(pre.CHOICES) != BEFORE or pre.ordering() != pre.CHOICES.read_text():
        raise ValueError("Changed probe policy")
    short = io.load(earlier.DEST, PINS[7804])
    d = io.load(dev.DEST, PINS[7822])
    panel = capture(pre.cases(), json.loads(pre.CHOICES.read_text()))
    if set(panel["runs"][..., 0].flat) & (
        set(d["runs"][..., 0].flat) | set(short["runs"][..., 0].flat)
    ):
        raise ValueError("Reused development input")
    train = materialize(d["runs"], True)
    test = materialize(panel["runs"], False)
    if set(train["trainText"]) & set(test["testText"].flat):
        raise ValueError("Training overlap")
    general = np.array([*d["general"], *controls()])
    if len(set(general)) != 48:
        raise ValueError("Unexpected controls")
    return {
        "run": 7840,
        "registration": REG,
        "sources": [PINS[7804], PINS[7822]],
        "probeHash": BEFORE,
        "probeCommit": DECISION,
        "layout": "Test: tool, probe input, observed earlier version, observed new version, display order. Three evidence channels are earlier, new, joint. Training has time reversal in place of probe index. TrainMass columns are probability mass for A and B.",
    }, dict(**panel, **train, **test, coef=d["coef"], general=general)


if __name__ == "__main__":
    io.save(DEST, *report())
