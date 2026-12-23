"""R8681. Test the same conditional instruction against four unseen histories."""

import numpy as np
import rtm_repair_memodayboth_data as prior

REG = "b7ad461b5d6a94f7180aadaf280d87e3fafd1562"
io, PINS, MODELS, SEEDS = prior.io, prior.PINS, prior.MODELS, prior.SEEDS
NAMES = ("data", "extra", "qwen", "gemma", "policy", "score", "verify")
ARMS = (
    "symmetric",
    "pairedDirect",
    "hidden1",
    "hidden001",
    "text1",
    "text001",
    "off",
    "single",
    "alwaysCarrier",
    "noEpisode",
    "wrong",
    "restored",
    "compiled",
    "roleText1",
    "roleText001",
    "roleHidden1",
    "roleHidden001",
)
GRID = ((1, 1), (1, -1), (-1, 1), (-1, -1))


def file(n, label):
    if n not in range(8681, 8688) or NAMES[n - 8681] != label:
        raise ValueError("Unexpected diagnostic status run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaysubject-{label}.json"


def read(n):
    if n not in range(8681, 8688):
        raise ValueError("Unexpected run")
    return io.load(file(n, NAMES[n - 8681]), PINS[n])


def permutation():
    return np.random.default_rng(868101).permutation(256)


def cue(text):
    if any("가" <= c <= "힣" for c in text):
        return (
            text
            + "\n이 주문에 적용할 배송일을 고르세요.\n1. 처음 약속한 배송일\n2. 현재 표준 배송일\n번호:"
        )
    return (
        text
        + "\nChoose the date for this order.\n1. Original promised date\n2. Current standard date\nNumber:"
    )


def report():
    from rtm_repair_memodaysubject_cases import TEST
    from rtm_repair_memodaysubject_train import TRAIN

    tr, te = np.asarray(TRAIN), np.asarray(TEST)
    if tr.shape != (16, 2, 4) or te.shape != (32, 2, 4):
        raise ValueError("Expected paired four-way bilingual rules")
    train = tr.ravel()
    test = te.ravel()[permutation()]
    if len(set(train) | set(test)) != 384:
        raise ValueError("Unexpected duplicate training or test notice")
    from rtm_repair_memodaysubject_swap import partners

    return {
        "run": 8681,
        "registration": REG,
        "sources": [PINS[8641]],
        "shuffle": 868101,
        "layout": "Shuffled notices. No test targets. Append a fixed bilingual question for the backbone only.",
    }, {
        "train": train,
        "test": test,
        "swap": partners(test),
        "trainSwap": partners(train),
        "trainPrompts": np.array([cue(x) for x in train]),
        "prompts": np.array([cue(x) for x in test]),
        "general": prior.read(8641)["general"],
    }


if __name__ == "__main__":
    io.save(file(8681, "data"), *report())

PROFILE = {"paired_timed": ["symmetric", "single", "pairedDirect", "compiled"]}
