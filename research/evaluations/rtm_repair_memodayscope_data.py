"""R8563. Ask which source applies before disclosing either candidate value."""

import numpy as np
import rtm_repair_memodayreuse_data as prior

io, PINS, MODELS, NAMES = prior.io, prior.PINS, prior.MODELS, prior.NAMES
REG = "367ef64952c356b2c8377a5258342a145df5d97c"
SHUFFLE = 856301
ARMS = (
    "internal",
    "noSteer",
    "mlpWrite",
    "linearH",
    "mlp",
    "ridgeH01",
    "ridgeH1",
    "ridgeF01",
    "ridgeF1",
    "frozen",
    "linearF",
    "off",
    "noEpisode",
    "noRelation",
    "copy",
    "external",
    "directProjection",
    "flip",
)
SEEDS = (851811, 851812, 851813)
TIMED = (0, 14, 4, 10)


def file(n, label):
    if n not in range(8563, 8570) or label != NAMES[n - 8563]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayscope-{label}.json"


def read(n):
    if n not in range(8563, 8570):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8563]), PINS[n])


def cue(text):
    if "Requested Region" in text and "Other Region" in text:
        return (
            text
            + "\nFor the Requested Region, choose the rule, without calculating any days.\n1. Honor the promise for this order.\n2. Use the supplier's standard schedule.\nRule number:"
        )
    if "대상 지역" in text and "다른 지역" in text:
        return (
            text
            + "\n일수를 계산하기 전에 대상 지역에 적용할 규칙을 고르세요.\n1. 이 주문의 개별 약정을 지킨다.\n2. 공급사의 표준 일정을 따른다.\n규칙 번호:"
        )
    raise ValueError("Missing destination markers")


def report():
    import rtm_repair_memodaykeys_data as keys
    from rtm_repair_memodayanchor_names import normalize
    from rtm_repair_memodayscope_text import bank, places

    original = keys.read(8539)
    previous = prior.read(8553)
    prior_names = {
        normalize(s, p)[0]
        for s, p in zip(previous["prompts"], previous["places"], strict=True)
    }
    shuffle = np.random.default_rng(SHUFFLE).permutation(256)
    notices = np.array(bank())[shuffle]
    names = np.array(places())[shuffle]
    marked, opposite = zip(
        *(normalize(s, p) for s, p in zip(notices, names, strict=True)), strict=True
    )
    if (
        len(set(notices)) != 256
        or len(set(marked)) != 128
        or set(marked)
        & (prior_names | set(original["trainMarked"]) | set(original["marked"]))
    ):
        raise ValueError("Duplicate policies")
    np.testing.assert_array_equal(original["trainPrompts"], bank("train"))

    def add(lines):
        return np.array([cue(s) for s in lines])

    out = {
        "prompts": notices,
        "places": names,
        "train": add(original["trainMarked"]),
        "trainOther": add(original["trainOpposite"]),
        "marked": add(marked),
        "other": add(opposite),
        "general": original["general"],
    }
    return {
        "run": 8563,
        "registration": REG,
        "sources": [PINS[8539], PINS[8553]],
        "shuffle": SHUFFLE,
        "layout": "One statement and a role reversal each followed by an identical language-specific question about the governing rule. No dates or test labels.",
    }, out


if __name__ == "__main__":
    io.save(file(8563, "data"), *report())
