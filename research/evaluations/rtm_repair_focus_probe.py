"""R6401. Observe real library responses after committing both possible choices."""

import numpy as np
import rtm_repair_focus_policy as policy
import rtm_repair_notice_probe as earlier

data = policy.data
io = policy.io
PINS = policy.PINS
channel = policy.channel
DEST = data.file(6401, "probe")
LOCK = "d011c8bd464189f29bc8bb94fd84c34ddb6a06ae"


def world(f, state, c):
    # The mock environment chooses which library setting toggles. Only the
    # pair of serialized before/after receipts goes to the observer.
    y = int(c["answers"][state])
    pair = []
    for axis in range(2):
        text, before = data.tools.call(f, axis, 0, "experiment")
        other, after = data.tools.call(f, axis, int(y == axis), "experiment")
        if text != other:
            raise ValueError("Changed request")
        pair.append((text, before, after))
    return tuple(pair)


def observe(c):
    index = np.empty((6, 8, 32), int)
    unique = {}
    for f, j, h in np.ndindex(6, 8, 32):
        sample = world(f, (j, h), c)
        index[f, j, h] = unique.setdefault(sample, len(unique))
    receipts = np.array(list(unique))
    changed = receipts[..., 1] != receipts[..., 2]
    if len(unique) != 12 or not (changed.sum(-1) == 1).all():
        raise ValueError("Non-identifying response")
    reply = changed.argmax(-1)[index]
    np.testing.assert_array_equal(reply, np.broadcast_to(c["answers"], reply.shape))
    return index, receipts, reply


def report():
    c = io.load(channel.support.DEST, PINS[6376])
    a = io.load(data.DEST, PINS[6394])
    keys = io.load(policy.DEST, PINS[6400])
    if not np.isin(keys["choice"], (-1, 0, 1)).all():
        raise ValueError("Invalid policy")
    index, receipts, reply = observe(c)
    calls = data.tools.call
    book = np.asarray(
        [calls(f, j, t, "probe") for f, j, t in np.ndindex(6, 2, 2)]
    ).reshape(6, 2, 2, 2)
    if (book[:, :, 0, 1] == book[:, :, 1, 1]).any() or not (
        book[:, :, 0, 0] == book[:, :, 1, 0]
    ).all():
        raise ValueError("Invalid probe book")
    ex = receipts[index[:, 0, 0], :, 0]
    past = a["book"][:, :, 0, 0]
    if (
        (ex == past).any()
        or (ex == book[:, :, 0, 0]).any()
        or (past == book[:, :, 0, 0]).any()
    ):
        raise ValueError("Repeated request")
    pred = np.empty((6, 2, 4, 4, 2), np.int8)
    probes = []
    for f, j, k in np.ndindex(6, 2, 4):
        answer = calls(f, j, int(a["cases"][k, j]), "probe")
        probes.append(answer)
        for i, prev in enumerate(a["cases"]):
            pred[f, j, i, k] = earlier.decode(prev, j, answer, book[f, j])
    return {
        "run": 6401,
        "registration": data.REG,
        "freeze": LOCK,
        "sources": [PINS[n] for n in (6376, 6394, 6400)],
        "experimentCalls": 4 * reply.size,
        "probeCalls": len(probes),
        "bookCalls": 24,
        "layout": "All counterfactual interventions are executed by the simulator. Store identical receipts once. Each arm reads one response for its intervention and one operation for inspection. Predicted settings by family, checked operation, initial and current pair.",
    }, {
        "index": index,
        "receipt": receipts,
        "reply": reply,
        "book": book,
        "probes": np.asarray(probes).reshape(6, 2, 4, 2),
        "prediction": pred,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
