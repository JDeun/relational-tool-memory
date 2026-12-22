"""R7435. Two anonymous Python operators with three distinct execution inputs."""

import numpy as np
import rtm_repair_apibind_data as prior

io, PINS, MODELS = prior.io, prior.PINS, prior.MODELS
REG = "4ce627e2425fc461f671adeff28701c591450834"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-apimemo-{label}.json"


DEST = file(7435, "data")


def panel(entries, general):
    if len(entries) != 32:
        raise ValueError("Missing operator pairs")
    ops = np.asarray([r[:2] for r in entries], str)
    runs = np.asarray([r[2:] for r in entries], str)
    if (
        ops.shape != (32, 2)
        or runs.shape != (32, 3, 3)
        or (ops[:, 0] == ops[:, 1]).any()
    ):
        raise ValueError("Malformed records")
    for items in runs:
        if len(set(items[:, 0])) != 3 or len(set(items[:, 1:].flat)) != 6:
            raise ValueError("Repeated input or output")
        for x, a, b in items:
            if not (
                x.startswith("(")
                and x.endswith(")")
                and all(v.isascii() and v.isprintable() for v in (x, a, b))
            ):
                raise ValueError("Malformed arguments or non-printable value")
            if max(len(a), len(b)) > 18 or len(x) > 28:
                raise ValueError("Exceeded fixed widths")
    return {
        "operators": ops,
        "runs": runs,
        "general": general,
        "rows": np.array(list(np.ndindex(32, 2, 2)), dtype=np.int64),
    }


def report():
    from rtm_repair_apimemo_numeric import entries as numeric
    from rtm_repair_apimemo_text import entries as text

    return {
        "run": 7435,
        "registration": REG,
        "sources": [PINS[7411]],
        "layout": "32 opaque operator pairs. Each row: argument tuple repr and two repr outputs. Rows are past execution, independent probe and test. Only the first two rows enter detached memory. Both query outputs are answer options.",
    }, panel(numeric() + text(), io.load(prior.DEST, PINS[7411])["general"])


if __name__ == "__main__":
    io.save(DEST, *report())
