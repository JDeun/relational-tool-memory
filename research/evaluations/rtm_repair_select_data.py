"""R6110. Third cohort, including indistinguishable historical exceptions."""

import json

import numpy as np
import rtm_repair_fresh as older
import rtm_repair_select_identical as identical
import rtm_repair_select_text as text
import rtm_repair_select_values as values

REG = "5e2a084198130cd667535e27cf1ea9de2ad997d2"
PINS = older.PINS
base = older.base
io = older.io
file = older.file
MODELS = older.MODELS
DEST = file(6110, "select")


def tools():
    items = identical.pairs() + values.pairs() + text.pairs()
    seen = {op[0] for pair in older.tools() + base.tools() for op in pair}
    if len(items) != 12 or len(seen) != 72:
        raise ValueError("Cohort size mismatch")
    for pair in items:
        if len(pair) != 2:
            raise ValueError("Missing operation")
        for name, _, inputs in pair:
            if name in seen or len(inputs) != 6 or len(set(map(repr, inputs))) != 6:
                raise ValueError(f"Repeated operation or input {name}")
            seen.add(name)
    return items


def schedule():
    rng = np.random.default_rng(611001)
    return np.stack([rng.permutation(4) for _ in range(12)])


def validate(items):
    collisions = type_errors = 0
    for pair in items:
        old = [base.observe(pair, i, 1) for i in range(2)]
        collisions += old[0] == old[1]
        for i in range(2):
            for t in range(1, 6):
                msg = base.observe(pair, i, t)
                if (
                    not msg
                    or base.observe(pair, i, t, i)
                    or base.observe(pair, i, t, 1 - i) != msg
                ):
                    raise ValueError("Intervention is not diagnostic")
                if t in (3, 5) and msg == old[i]:
                    raise ValueError("Expected a different failure", pair[i][0])
                if t == 3 and msg.startswith("TypeError:"):
                    type_errors += 1
    if not 3 <= collisions < 12 or type_errors > 12:
        raise ValueError("Ineligible cohort", collisions, type_errors)
    return collisions, type_errors


def report():
    items = tools()
    collisions, types = validate(items)
    v = base.cases(items, schedule())
    versions = []
    for i, name in enumerate(MODELS):
        path = file(6082 + i, "fit-" + name)
        v[name + "_directions"] = io.load(path, PINS[6082 + i])["directions"]
        versions.append(json.loads(path.read_text())["revision"])
    return {
        "run": 6110,
        "registration": REG,
        "sources": [PINS[6082], PINS[6083]],
        "revisions": versions,
        "identical": collisions,
        "farTypeErrors": types,
        "layout": "Two histories and four queries per pair. No current labels, repair or inspection results. Unchanged writes and checkpoints.",
    }, v


if __name__ == "__main__":
    io.save(DEST, *report())
