"""R6967. Identical intervention responses under two different edit paths."""

import numpy as np
import rtm_repair_canary_data as base

io, PINS, MODELS = base.io, base.PINS, base.MODELS
REG = "3acb6168b375a40bfccb3f4c889c8593cb4b985e"
SEED = 696707
COUNTS = (0, 1, 4)
METHODS = (
    "recode",
    "read_only",
    "same_sign",
    "third_off",
    "reference",
    "fixed_cache",
    "neutral",
    "strong",
    "explicit",
    "explicit_off",
    "explicit_blank",
    "route",
    "lexical",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-anchorway-{label}.json"


DEST = file(6967, "data")


def keys():
    return base.keys(SEED)


def exercise(b, path, cause, active, call):
    """Keep the tools fixed. Write either a cache slot or its source slot."""
    if path not in (0, 1) or cause not in (0, 1) or active not in (0, 1):
        raise ValueError("Invalid path")
    # B keeps its own observed value unless a connection to the source
    # (L) or the observed-cache slot (E) is active in this archived entry.
    state = {"cache": 1, "source": 1, "local": 1}
    endpoint = ("cache", "source")[path]
    read = ("source", "cache")[cause] if active else "local"

    def response():
        return call(b, state[read], 0)

    baseline = response()
    repeat = response()
    try:
        state[endpoint] = 0
        changed = response()
    finally:
        state[endpoint] = 1
    restored = response()
    if baseline != repeat or baseline != restored or changed[0] != baseline[0]:
        raise ValueError("Failed restoration or input mismatch")
    return tuple(x[1] for x in (baseline, repeat, changed, restored))


def report():
    import rtm_repair_anchorway_tools as tools
    from rtm_repair_anchorway_en import EN
    from rtm_repair_anchorway_ko import KO

    meta, data = base.panel(EN, KO, tools, SEED)
    traces = np.array(
        [exercise(*args, tools.call) for args in np.ndindex(8, 2, 2, 2)]
    ).reshape(8, 2, 2, 2, 4)
    signs = np.where(traces[..., 2] == traces[..., 0], 1, -1).astype(np.int8)
    trace_signs = signs[data["pair"][:, ::-1], 0, 1, ::-1]
    np.testing.assert_array_equal(trace_signs, data["receipt"])
    # Four active and three inactive equally weighted archived strata.
    counts = (signs < 0) @ np.array([3, 4])
    np.testing.assert_array_equal(counts.sum(-1), np.full((8, 2), 4))
    data.update(pathTrace=traces, pathSign=signs)
    meta.update(
        run=6967,
        registration=REG,
        methods=METHODS,
        paths=["cache", "source"],
        conditions=COUNTS,
        layout="R6933 format plus actual B outputs for tool, path (cache, source), cause (L,E), active (no,yes), and four steps (before, repeat, edit, restore). The latent routing and activation mixture are simulated.",
    )
    return meta, data


if __name__ == "__main__":
    io.save(DEST, *report())
