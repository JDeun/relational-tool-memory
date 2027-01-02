"""JUNIPER. Freeze new observations and replay one edit with fixed calibration evidence."""

import json
from random import Random

import rtm_repair_memodaydory_almond as a
import rtm_repair_memodaydory_chestnut as chestnut
import rtm_repair_memodaydory_pinecone as pinecone


def observe(rng, device, control):
    sign = 1 if rng.randrange(32) < a.response(device, control) else -1
    return (*control, sign)


def soft(rows):
    return chestnut.transfer(chestnut.archive(rows), "soft")


def calibrate(rng, current, tree):
    """Only the response sampler sees the current device."""
    controls = []
    for _ in range(2):
        row = observe(rng, current, tree["a"])
        controls.append(row)
        tree = tree["children"][int(row[-1] == 1)]
    return controls, tree


def replay(rows, controls):
    weights = soft(rows)
    for x, y, e, s, sign in controls:
        weights = a.children(weights, (x, y, e, s))[int(sign == 1)]
    weights = chestnut.reduce_weights(weights)
    return {
        "w": weights,
        "m": [str(value) for value in pinecone.moments(weights)],
        "policy": [a.answer(weights, history)[0] for history in a.HIST],
    }


def freeze(index, rows, current, rng):
    tree = chestnut.tree(soft(rows), "soft")
    a.plan.cache_clear()
    a.final.cache_clear()
    controls, leaf = calibrate(rng, current, tree)
    original = replay(rows, controls)
    if original["w"] != leaf["w"] or original["policy"] != leaf["policy"]:
        raise ArithmeticError("replayed observations disagree with the chosen leaf")
    first = rows[0]
    corrected_rows = [(*first[:-1], -first[-1]), *rows[1:]]
    return {
        "id": index,
        "rows": rows,
        "controls": controls,
        "original": original,
        "corrected": replay(corrected_rows, controls),
    }


def generate():
    devices = list(a.HYPS) * 4
    Random(1773100).shuffle(devices)
    result = []
    for index, old in enumerate(devices):
        rng = Random(1773101 + index)
        settings = list(a.CONTROL) * 3
        rng.shuffle(settings)
        rows = [observe(rng, old, control) for control in settings]
        # Uniform reselection includes drawing the original device again.
        current = rng.choice(a.HYPS) if rng.randrange(2) else old
        result.append(freeze(index, rows, current, rng))
    return result


if __name__ == "__main__":
    print(json.dumps(generate(), sort_keys=True))
