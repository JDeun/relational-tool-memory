"""R7096. Separate history, value allocation, display order and live targets."""

import numpy as np
import rtm_repair_unique_data as prev

io, PINS, MODELS = prev.io, prev.PINS, prev.MODELS
REG = "9410088ffed354c1967cca6543966a5856f53eba"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-tagbank-{label}.json"


DEST = file(7096, "data")
STATES = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1], [0, 1], [1, 0]], dtype=np.int8)


def literal(x, y):
    return f"`{x}` -> `{y}`:"


def panel(values, *, seeds=(709601, 709602, 709603), tools=None):
    if tools is None:
        import rtm_repair_tagbank_tools as tools

    if values.shape != (8, 20) or len(set(values.flat)) != 160:
        raise ValueError("Missing or repeated input")
    value, roles, display = [np.random.default_rng(s) for s in seeds]
    history_index = np.array(list(np.ndindex(8, 2, 2, 2)))
    history = []
    for g, lng, side, v in history_index:
        x = values[g, 2 * lng + v]
        history.append((x, tools.execute(g, side, x)))
    idx, example, order = [], [], []
    for g in range(8):
        xset = value.permutation(values[g, 4:])
        for j, (lng, side, _) in enumerate(
            roles.permutation(np.array(list(np.ndindex(2, 2, 4))))
        ):
            x = xset[j]
            y = tools.execute(g, side, x)
            if y == tools.execute(g, 1 - side, x):
                raise ValueError("Ambiguous example")
            idx.append((g, lng, side))
            order.append(display.permutation(4) + 4 * (2 * g + lng))
            example.append((x, y))
    return {
        "description": np.asarray(tools.NAMES),
        "order": np.array(order),
        "index": np.array(idx),
        "example": np.array(example),
        "historyIndex": history_index,
        "historyExample": np.array(history),
        "receipt": (1 - 2 * history_index[:, 2]).astype(np.int8),
        "history": np.array([literal(*pair) for pair in history]),
        "query": np.array([literal(*pair) for pair in example]),
        "intro": np.array(
            [
                "Choose the operation that produced the requested output.",
                "예시를 보고 원하는 결과를 만든 작업을 고르세요.",
            ]
        ),
        "context": np.array(["Examples", "과거 사례"]),
        "request": np.array(["Request", "새 요청"]),
        "tail": np.array(["Answer (A or B):", "답 (A 또는 B):"]),
    }


def report():
    import unicodedata

    from rtm_repair_tagbank_tools import bank

    def norm(x):
        return "".join(unicodedata.normalize("NFC", x).casefold().split())

    old = io.load(prev.DEST, PINS[7081])
    values = bank()
    before = {
        norm(x)
        for field in ("inputs", "historyExample", "calibrationExample", "example")
        for x in old[field].flat
    }
    if before.intersection(map(norm, values.flat)):
        raise ValueError("Overlap with prior records")
    data = panel(values)
    return {
        "run": 7096,
        "registration": REG,
        "sources": [PINS[7081]],
        "layout": "Eight new pairs, four distinct history inputs (two per language, each with both responses) and sixteen unique live inputs per pair. Order is the four history row IDs to display. Seeds 709601 for values, 709602 for language/target, 709603 for display order. Query and history strings do not contain role tags.",
    }, dict(data, general=old["general"])


if __name__ == "__main__":
    io.save(DEST, *report())
