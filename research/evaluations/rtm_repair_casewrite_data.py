"""R7051. Independent historical examples and unseen requests sharing real operations."""

import numpy as np
import rtm_repair_aliasbind_data as old

io, PINS, MODELS = old.io, old.PINS, old.MODELS
REG = "83ef1ae23c6a6b0987623adebcfe4a2ea7477ab4"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-casewrite-{label}.json"


DEST = file(7051, "data")


def render(descriptions, sets, idx):
    prompts = []
    for g, lang, side, v in idx:
        text = sets[lang][g][side][v]
        tail = (
            f"Request: {text}\nWhich operation was requested?\nAnswer:",
            f"요청: {text}\n어떤 작업을 요청했나요?\n답:",
        )[lang]
        a, b = descriptions[g]
        prompts.append([f"A. {a}\nB. {b}\n{tail}", f"A. {b}\nB. {a}\n{tail}"])
    return np.array(prompts)


def requests():
    import rtm_repair_casewrite_examples as examples
    import rtm_repair_casewrite_queries as queries

    h = np.array(list(np.ndindex(8, 2, 2, 2)))
    i = h[np.random.default_rng(705107).permutation(len(h))]
    tests = render(queries.DESCRIPTIONS, (queries.EN, queries.KO), i)
    train = render(queries.DESCRIPTIONS, (examples.EN, examples.KO), h)
    return {"index": i, "prompt": tests, "historyIndex": h, "history": train}


def examine(data, previous):
    seen = set()
    for rows in (data["history"], data["prompt"], previous["prompt"]):
        if rows.shape != (64, 2):
            raise ValueError("Missing paired prompts")
        for a, b in rows:
            x, y = a.splitlines(), b.splitlines()
            if (
                len(x) != 5
                or x[2:] != y[2:]
                or x[0][3:] != y[1][3:]
                or x[1][3:] != y[0][3:]
            ):
                raise ValueError("Unpaired displays")
            body = " ".join(x[2].partition(": ")[2].casefold().split())
            if not body or body in seen:
                raise ValueError("Duplicated or empty request")
            seen.add(body)
    for key in ("inputs", "outputs"):
        if np.isin(data[key], previous[key]).any():
            raise ValueError("Repeated probe")


def historic(traces, index):
    # Archived episodes in canonical orientation. Label only the responding
    # function. No test side or held-out diagnostic enters the memory bank.
    return np.array(
        [
            old.infer(traces[g, 0, :, 1], traces[g, 0, side, 1])
            for g, _, side, _ in index
        ],
        dtype=np.int8,
    )


def report():
    import rtm_repair_casewrite_tools as tools

    data = requests()
    prev = io.load(old.DEST, PINS[7036])
    inputs, outputs = tools.library()
    data.update(
        inputs=inputs,
        outputs=outputs,
        signal=old.traces(outputs),
        coef=prev["coef"],
        receipt=historic(outputs, data["historyIndex"]),
    )
    examine(data, prev)
    return {
        "run": 7051,
        "registration": REG,
        "sources": [PINS[7036], PINS[7040]],
        "layout": "R7036 display order, language, stage and operation axes. History and historyIndex use independently written requests, sorted by group, language, operation and variant. Receipt is the signed canonical role of the historical response; these are constructed successful examples.",
    }, data


if __name__ == "__main__":
    io.save(DEST, *report())
