"""R6258. Execute the selected probe and commit both settings before scoring."""

import numpy as np
import rtm_repair_notice_policy as policy

data = policy.data
io = policy.io
PINS = policy.PINS
FREEZE = "54ddd36410531768cee81cb9b70cf4d7f52d1de9"
DEST = data.file(6258, "probe")


def codebook():
    # Known settings on a local reference instance. The deployed instance
    # only answers one selected diagnostic for each possible world.
    raw = [data.tools.call(f, j, k, "probe") for f, j, k in np.ndindex(6, 2, 2)]
    book = np.asarray(raw).reshape(6, 2, 2, 2)
    if (book[:, :, 0, 1] == book[:, :, 1, 1]).any() or (
        book[:, :, 0, 0] != book[:, :, 1, 0]
    ).any():
        raise ValueError("Ambiguous probe")
    return book


def decode(old, selected, receipt, formats):
    matches = np.all(formats == receipt, axis=1)
    if matches.sum() != 1:
        raise ValueError("Unrecognized receipt")
    guess = old.copy()
    guess[selected] = matches.argmax()
    return guess


def report():
    a = io.load(data.DEST, PINS[6254])
    choices = io.load(policy.DEST, PINS[6257])["choice"]
    book = codebook()
    if np.any(book[:, :, 0, 0] == a["history"][:, 0, 0, 0, :, 0]):
        raise ValueError("Repeated past input")
    # Enumerate both possible branches only at evaluation time. A logged
    # response is memoized for identical tool, selected axis and current mode.
    states = a["cases"]
    outputs = np.empty((6, 2, 4, 4, 2), np.int8)
    observations = []
    for f, j in np.ndindex(6, 2):
        for i, current in enumerate(states):
            receipt = data.tools.call(f, j, int(current[j]), "probe")
            observations.append(receipt)
            for b, old in enumerate(states):
                outputs[f, j, b, i] = decode(old, j, receipt, book[f, j])
    result = outputs[a["family"][:, None], choices]
    return {
        "run": 6258,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [PINS[6254], PINS[6257]],
        "referenceCalls": 24,
        "probeCalls": 48,
        "layout": "Book: family, operation, known setting, input/output. Receipts: family, inspected operation, current pair, input/output. Output table is indexed only by the chosen probe, prior and current worlds. Predictions append initial pair, current pair and two predicted settings to the choice axes.",
    }, {
        "book": book,
        "receipts": np.array(observations).reshape(6, 2, 4, 2),
        "outputs": outputs,
        "prediction": result,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
