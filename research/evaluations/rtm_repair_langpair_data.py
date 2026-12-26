"""R7018. Cross request language and description language for the same intents."""

import numpy as np
import rtm_repair_rolepanel_data as previous

io, PINS, MODELS = previous.io, previous.PINS, previous.MODELS
REG = "eca5836be3b244b2092467d55d6990ab5ced3767"
PANELS = ("original", "request", "description", "both")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-langpair-{label}.json"


DEST = file(7018, "data")


def keys(index):
    if index not in range(4):
        raise ValueError("Unknown language panel")
    pair, side, lang, version = previous.keys()
    return pair, side, lang ^ (index & 1), version


def translations(data):
    from rtm_repair_langpair_text import DESC_KO, EN_FROM_KO, KO_FROM_EN
    from rtm_repair_rolepanel_tools import DESCRIPTIONS

    if len(DESC_KO) != 8 or any(
        x.split()[0] != y.split()[0] for x, y in zip(DESC_KO, DESCRIPTIONS, strict=True)
    ):
        raise ValueError("Changed operation name")
    rows = []
    for j in (1, 2, 3):
        pair, side, lang, version = keys(j)
        np.testing.assert_array_equal(pair, data["pair"])
        block = []
        for i, items in enumerate(pair):
            base = data["route"][i, 0].splitlines()
            header = DESC_KO if j & 2 else DESCRIPTIONS
            tail = base[2:]
            if j & 1:
                tool = items[side[i]]
                query = (EN_FROM_KO, KO_FROM_EN)[lang[i]][tool][version[i]]
                tail = (
                    ["요청: " + query, "어떤 작업을 요청했나요?", "답:"]
                    if lang[i]
                    else [
                        "Request: " + query,
                        "Which operation is requested?",
                        "Answer:",
                    ]
                )
            block.append(
                [
                    "\n".join(["A. " + header[a], "B. " + header[b], *tail])
                    for a, b in (items, items[::-1])
                ]
            )
        rows.append(block)
    route = np.asarray(rows)
    if (
        len(set(route.ravel())) != 384
        or len({s.splitlines()[2] for s in route.ravel()}) != 128
    ):
        raise ValueError("Missing paired requests")
    prompt = np.asarray(
        [s.replace("\n", ". State: pending\n", 2) for s in route.ravel()]
    ).reshape(route.shape)
    return route, prompt


def report():
    data = io.load(previous.DEST, PINS[7012])
    data["route"], data["prompt"] = translations(data)
    return {
        "run": 7018,
        "registration": REG,
        "sources": [PINS[7012]],
        "newPanels": PANELS[1:],
        "layout": "New route and prompt arrays by language panel, original ticket and order. Request changes include the question wrapper. Description changes retain the function identifier. Other arrays, including both frozen readouts, are identical to R7012.",
    }, data


if __name__ == "__main__":
    io.save(DEST, *report())
