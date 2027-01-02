"""APRICOT. Replay every single-row correction against one fixed calibration history."""

import json
from random import Random

import rtm_repair_memodaydory_almond as a
import rtm_repair_memodaydory_juniper as juniper


def freeze(index, rows, current, rng):
    record = juniper.freeze(index, rows, current, rng)
    # JUNIPER already replayed the edit at index zero.
    edits = [record.pop("corrected")]
    for i in range(1, len(rows)):
        changed = rows.copy()
        changed[i] = (*rows[i][:-1], -rows[i][-1])
        edits.append(juniper.replay(changed, record["controls"]))
    record["edits"] = edits
    return record


def generate():
    devices = list(a.HYPS) * 4
    Random(1776100).shuffle(devices)
    result = []
    for index, old in enumerate(devices):
        rng = Random(1776101 + index)
        settings = list(a.CONTROL)
        rng.shuffle(settings)
        rows = [juniper.observe(rng, old, control) for control in settings]
        current = rng.choice(a.HYPS) if rng.randrange(2) else old
        result.append(freeze(index, rows, current, rng))
    return result


if __name__ == "__main__":
    print(json.dumps(generate(), sort_keys=True))
