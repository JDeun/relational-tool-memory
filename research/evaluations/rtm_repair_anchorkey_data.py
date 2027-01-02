"""R6976. Put identical archived examples before each controller and its ablations."""

import json

import numpy as np
import rtm_repair_anchorway_data as old

io, PINS, MODELS = old.io, old.PINS, old.MODELS
REG = "855a7832805c441366439dff0a40e29760d694e4"
MODES = ("full", "swap", "noKey", "keyOnly", "blank")
METHODS = (*MODES, "exact")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-anchorkey-{label}.json"


DEST = file(6976, "data")


def examples(data, descriptions):
    # Stage one has no path response, ticket target or current settings.
    lines = []
    for i, name in enumerate(descriptions):
        record = [data["inputs"][i, 1], *data["outputs"][i, 1]]
        if record[1] == record[2] or record[0] == data["inputs"][i, 0]:
            raise ValueError("Invalid historical example")
        example = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        lines.append(f"{name}. Example [input,off,on]: {example}")
    if len(set(lines)) != 8 or any(
        len(line.splitlines()) != 1 or "State: pending" in line for line in lines
    ):
        raise ValueError("Ambiguous log")
    return np.asarray(lines)


def prompts(pair, route, archive):
    if (
        pair.shape != (64, 2)
        or route.shape != pair.shape
        or not np.isin(pair, range(8)).all()
        or np.any(pair[:, 0] == pair[:, 1])
    ):
        raise ValueError("Invalid candidate set")
    rows = []
    for ids, displays in zip(pair, route, strict=True):
        rest = [s.splitlines()[2:] for s in displays]
        if rest[0] != rest[1] or len(rest[0]) != 3:
            raise ValueError("Inconsistent request")
        suffix = "\n".join(rest[0])
        rows.append(
            [
                f"A. {archive[a]}. State: pending\nB. {archive[b]}. State: pending\n{suffix}"
                for a, b in (ids, ids[::-1])
            ]
        )
    return np.asarray(rows)


def report():
    import rtm_repair_anchorway_tools as tools

    data = io.load(old.DEST, PINS[6967])
    records, outputs = tools.library()
    np.testing.assert_array_equal(records, data["inputs"])
    np.testing.assert_array_equal(outputs, data["outputs"])
    archive = examples(data, tools.DESCRIPTIONS)
    text = prompts(data["pair"], data["route"], archive)
    return {
        "run": 6976,
        "registration": REG,
        "sources": [PINS[6967]],
        "methods": METHODS,
        "layout": "Same requests and tool pairs as R6967. Historical stage 1 examples in fixed [input,off,on] order. Both displays ask which operation. No target in the archive.",
    }, {
        "prompt": text,
        "pair": data["pair"],
        "archive": archive,
        "receipt": data["receipt"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
