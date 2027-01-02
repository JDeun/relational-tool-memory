"""CLOVE. Draw a held-out event once, with separate histories, replies and labels."""

import json
from fractions import Fraction
from itertools import product
from random import Random

import rtm_repair_memodaydory_mint as mint

PRIORS = (Fraction(1, 4), Fraction(3, 8), Fraction(5, 8), Fraction(3, 4))
LABEL = {xy: i for i, xy in enumerate(product(mint.SIGNS, repeat=2))}


def draw(device, q, size=512):
    hw = mint.wiring(device)
    rng = Random(f"clove/1764101/{device}/{q}")
    histories, replies, answers = [], [], []
    for _ in range(size):
        x = rng.choice(mint.SIGNS)
        y = rng.choice(mint.SIGNS)
        link = 1 if rng.randrange(q.denominator) < q.numerator else -1
        signals = mint.trial(rng, hw, x, y, link)
        histories.append(signals[:5])
        replies.append(signals[5:])
        answers.append(LABEL[x, y])
    return {
        "device": device,
        "q": str(q),
        "histories": histories,
        "replies": replies,
        "answers": answers,
    }


if __name__ == "__main__":
    blocks = [draw(device, q) for device in mint.SEEDS for q in PRIORS]
    print(json.dumps(blocks, sort_keys=True))
