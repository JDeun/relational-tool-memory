"""R7463. Orthogonalize the requested source, the slip and the hidden function."""

import numpy as np
import rtm_repair_memolive_data as prior
from rtm_repair_memoroute_phrases import TEST

io, PINS, MODELS, WEIGHTS = prior.io, prior.PINS, prior.MODELS, prior.WEIGHTS
REG = "678b5bd467eac433c6c2078cd1eed04436edf5e3"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoroute-{label}.json"


DEST = file(7463, "data")
ROWS = np.array(list(np.ndindex(32, 4, 2, 2, 2, 2)))

TRAIN = (
    ("Report S only. Leave out F.", "‘S’만 답하세요. ‘F’는 생략하세요."),
    (
        "Take the answer supplied by S even if F disagrees.",
        "‘S’의 결과를 따르세요. ‘F’와 달라도 됩니다.",
    ),
    ("Omit F. Return the value given by S.", "‘F’를 건너뛰고 ‘S’의 값을 반환하세요."),
    (
        "We have ruled out F and need a reading of S.",
        "‘F’는 배제했으므로 ‘S’에 해당하는 답이 필요합니다.",
    ),
)


def phrases():
    train = [
        [(t, t.translate(str.maketrans("FS", "SF"))) for t in pair] for pair in TRAIN
    ]
    a = np.asarray([train, TEST])
    if a.shape != (2, 4, 2, 2) or len(np.unique(a)) != 32:
        raise ValueError("Unexpected split overlap")
    for idx, t in np.ndenumerate(a[..., 0]):
        if (
            t.count("F") != 1
            or t.count("S") != 1
            or a[idx + (1,)] != t.translate(str.maketrans("FS", "SF"))
            or (t.index("S") < t.index("F")) != (idx[1] < 2)
        ):
            raise ValueError("Unbalanced roles")
    return a


def fields(request, lang, literal, rev):
    x, a, b = request
    lead = (
        ("Function call F", "함수 호출 F")[lang]
        + x
        + "\n"
        + ("Printed slip S = ", "전표 S = ")[lang]
        + (a, b)[literal]
        + "\n"
    )
    options = (
        "\nA. ",
        (a, b)[rev],
        "\nB. ",
        (b, a)[rev],
        ("\nAnswer (A or B):", "\n정답 (A 또는 B):")[lang],
    )
    return lead, options


def report():
    old = io.load(prior.prior.DEST, PINS[7447])
    live = io.load(prior.DEST, PINS[7459])
    if not np.array_equal(old["runs"], live["runs"]):
        raise ValueError("Stale calls")
    data = {
        "runs": np.stack([old["train"], live["runs"]]),
        "rows": ROWS,
        "phrases": phrases(),
    }
    for name in MODELS:
        for k in WEIGHTS:
            data[name + "_" + k] = live[name + "_" + k]
    return {
        "run": 7463,
        "registration": REG,
        "sources": [PINS[7447], PINS[7459]],
        "layout": "Train/test, item, style, language, slip candidate, required source (S/F), display order. Both world outcomes crossed after prompt encoding.",
    }, data


if __name__ == "__main__":
    io.save(DEST, *report())
