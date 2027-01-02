"""R6988. Freeze a new bilingual operation panel before comparing write axes."""

import numpy as np
import rtm_repair_anchorway_data as parent

io, PINS, MODELS = parent.io, parent.PINS, parent.MODELS
SEED = 698807
REG = "7a67c024ebcbaa56364d5901b8f7f53b8fd8f4e0"
METHODS = (
    "split",
    "shared",
    "signal",
    "status",
    "blank",
    "route",
    "lexical",
    "splitExact",
    "sharedExact",
    "splitSoft",
    "blankSoft",
    "routeSoft",
    "strong",
    "neutral",
    "wrong",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-glass-{label}.json"


DEST = file(6988, "data")


def keys():
    return parent.base.keys(SEED)


def report():
    import rtm_repair_glass_tools as tools
    from rtm_repair_glass_en import EN
    from rtm_repair_glass_ko import KO

    return build(EN, KO, tools, SEED)


def build(EN, KO, tools, seed):
    meta, raw = parent.base.panel(EN, KO, tools, seed)
    raw["prompt"] = np.array(
        [
            [s.replace("\n", ". State: pending\n", 2) for s in row]
            for row in raw["route"]
        ]
    )
    for k in ("train", "learn", "mean"):
        del raw[k]
    traces = np.array(
        [parent.exercise(*args, tools.call) for args in np.ndindex(8, 2, 2, 2)]
    ).reshape(8, 2, 2, 2, 4)
    path = np.where(traces[..., 0] == traces[..., 2], 1, -1).astype(np.int8)
    np.testing.assert_array_equal(
        path[raw["pair"][:, ::-1], 0, 1, ::-1], raw["receipt"]
    )
    raw.update(pathTrace=traces, pathSign=path)
    previous = io.load(parent.DEST, PINS[6967])
    if set(raw["inputs"].ravel()) & set(previous["inputs"].ravel()):
        raise ValueError("Repeated archive input")
    if any(
        s.count("State: pending") != 2 or len(s.splitlines()) != 5
        for s in raw["prompt"].ravel()
    ):
        raise ValueError("Malformed candidate prompt")
    meta.update(
        run=6988,
        registration=REG,
        methods=METHODS,
        sources=[*meta["sources"], PINS[6967]],
        layout="64 held-out bilingual requests on eight library operations. Paired displays with status slots and shorter selectors. Same trace convention as R6967. Neither a target label nor current settings are included in the question.",
    )
    return meta, raw


if __name__ == "__main__":
    io.save(DEST, *report())
