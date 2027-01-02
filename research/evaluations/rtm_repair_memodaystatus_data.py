"""R8657. Test the same conditional instruction against four unseen histories."""

import numpy as np
import rtm_repair_memodayboth_data as prior

REG = "2509764af6de5f711b7015a683c6447f531f6452"
io, PINS, MODELS, SEEDS = prior.io, prior.PINS, prior.MODELS, prior.SEEDS
NAMES = ("data", "extra", "qwen", "gemma", "policy", "score", "verify")
ARMS = (
    "internal",
    "matched",
    "hidden1",
    "hidden001",
    "text1",
    "text001",
    "off",
    "copy",
    "old",
    "noCurrent",
    "wrong",
    "restored",
    "compiled",
)
GRID = ((1, 1), (1, -1), (-1, 1), (-1, -1))


def file(n, label):
    if n not in range(8657, 8664) or NAMES[n - 8657] != label:
        raise ValueError("Unexpected diagnostic status run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaystatus-{label}.json"


def read(n):
    if n not in range(8657, 8664):
        raise ValueError("Unexpected run")
    return io.load(file(n, NAMES[n - 8657]), PINS[n])


def permutation():
    return np.random.default_rng(865701).permutation(256)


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
    from rtm_repair_memodaystatus_cases import TEST
    from rtm_repair_memodaystatus_train import TRAIN

    tr, te = np.asarray(TRAIN), np.asarray(TEST)
    if tr.shape != (16, 2, 4) or te.shape != (32, 2, 4):
        raise ValueError("Expected paired four-way bilingual rules")
    train = tr.ravel()
    test = te.ravel()[permutation()]
    if len(set(train) | set(test)) != 384:
        raise ValueError("Unexpected duplicate training or test notice")
    return {
        "run": 8657,
        "registration": REG,
        "sources": [PINS[8641]],
        "shuffle": 865701,
        "layout": "Shuffled notices. No test targets. Append a fixed bilingual question for the backbone only.",
    }, {
        "train": train,
        "test": test,
        "trainPrompts": np.array([cue(x) for x in train]),
        "prompts": np.array([cue(x) for x in test]),
        "general": prior.read(8641)["general"],
    }


if __name__ == "__main__":
    io.save(file(8657, "data"), *report())
