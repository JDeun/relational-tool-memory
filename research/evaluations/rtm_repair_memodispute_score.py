"""R8195. Execute the selected request, then evaluate the other seven cases."""

import numpy as np
import rtm_repair_memodispute_data as p
from rtm_repair_memoauditroute_policy import DEST as SECOND
from rtm_repair_memoauditscope_policy import DEST as THIRD
from rtm_repair_memodispute_metrics import metrics
from rtm_repair_memoquotaact_cases import LANES, accepts
from rtm_repair_memotopic_cases import TRANSPORTS

io, PINS = p.io, p.PINS
LOCK = "LOCK8194"
SECOND_LOCK = "CHECK8197"
THIRD_LOCK = "CHECK8200"
COMMIT = "COMMIT8194"
DEST = p.file(8195, "score")


def submit(kind, receipt, transport, lane):
    # Replay the selected context through local OpenAPI or MCP validators.
    # The binary condition is an experimental addition, not a native R436 output.
    args = TRANSPORTS[int(transport)], "south", LANES[int(lane)]
    a, b, c, d = [int(accepts(*args, 2 + int(v), args[2], 7)) for v in receipt[:4]]
    q = int(receipt[4])
    if not accepts(*args, 2 + q, args[2], 6 + q) or [a, b, c, d] != list(receipt[:4]):
        raise ValueError("Stored approval no longer reproducible")
    return int((q, a ^ b, c ^ d, (a ^ b) == (c ^ d))[kind // 2]) ^ (kind % 2)


def response(d, h, original, call):
    order = 128 + np.random.default_rng(p.SEED).permutation(128)
    kind = original["kind"][order]
    group = original["group"][order]
    bits = d["bits"][128:]
    np.testing.assert_array_equal(original["bits"][order], bits)
    mask = h["states"] == h["choice"][..., None]
    if mask.shape != (2, 128, 8) or not (mask.sum(-1) == 1).all():
        raise ValueError("Ambiguous request")
    result = np.empty((2, 128), np.int64)
    for m, i in np.ndindex(2, 128):
        row = order[i]
        result[m, i] = call(
            int(kind[i]),
            bits[i, mask[m, i].argmax()].copy(),
            original["transport"][row],
            original["lane"][row],
        )
    return result, ~mask, kind, group


def outcomes(a, reply):
    ix = np.arange(2)[:, None], np.arange(128)
    clean = a[*ix, reply]
    wrong = a[*ix, 1 - reply, ..., :1]
    return np.concatenate((clean, wrong), axis=-1)


def report():
    if (
        PINS.get(8194) != LOCK
        or PINS.get(8197) != SECOND_LOCK
        or PINS.get(8200) != THIRD_LOCK
    ):
        raise ValueError("All three policies must be frozen")
    h = io.load(p.file(8194, "policy"), LOCK)
    io.load(SECOND, SECOND_LOCK)
    io.load(THIRD, THIRD_LOCK)
    d = io.load(p.DEST, PINS[8191])
    source = io.load(p.old.old.DEST, PINS[8167])
    reply, keep, kind, group = response(d, h, source, submit)
    a = outcomes(h["actions"], reply)
    target = p.old.old.answers(d["bits"][128:], kind)
    np.testing.assert_array_equal(
        target[None].repeat(2, axis=0)[~keep].reshape(2, 128), reply
    )
    z = metrics(a, target, keep, group, h["restored"], h["general"])
    return {
        "run": 8195,
        "registration": p.REG,
        "sources": [PINS[8167], PINS[8191], LOCK, SECOND_LOCK, THIRD_LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "One logical call per model and wording, assembled from local receipt validators. The queried state is excluded from every metric.",
    }, dict(reply=reply, keep=keep, kind=kind, group=group, target=target, **z)


if __name__ == "__main__":
    io.save(DEST, *report())
