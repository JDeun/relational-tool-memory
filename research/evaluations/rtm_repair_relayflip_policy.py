"""R6954. Reverse both evidence signs during the second display."""

import numpy as np
import rtm_repair_readback_policy as read
import rtm_repair_relaytest_data as data
import rtm_repair_relaytest_policy as frozen

io, PINS = data.io, data.PINS
REG = "f93601f37b3a674a19c23f417c52258ccae7468c"
METHODS = (
    "add",
    "project",
    "late_add",
    "late_project",
    "same_order",
    "damage",
    "explicit",
    "off",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-relayflip-{label}.json"


DEST = file(6954, "policy")


def raw_outputs(run, params):
    output = []
    for mode, k in (("add", 1), ("project", 1), ("off", 4)):
        head = np.repeat(frozen.decode(run[mode + "Hidden"], params), k, axis=0)
        plane = np.repeat(run[mode + "Plane"], k, axis=0)
        output.append(np.column_stack([plane, head[:, 2]]))
        output.append(head)
    return np.stack([output[i] for i in (0, 2, 1, 3, 4)])


def predict(raw, mean):
    if raw.shape != (5, 1024, 3) or not np.isfinite(raw).all():
        raise ValueError("Bad relay panel")
    i = np.arange(1024)
    d, u, z = read.layer.rows(64).T

    def recover(h, same=False):
        # xor 12 swaps order and d. xor 2 negates u and u*z at fixed z.
        other = h[i ^ (2 if same else 14)]
        bits = np.sign(h[:, :2] - other[:, :2])
        role = h[:, 2] if same else (h[:, 2] - other[:, 2]) / 2
        return bits, role

    items = [recover(h) for h in raw[:4]]
    items.extend(
        [
            recover(raw[0], True),
            recover(raw[0, i ^ 1]),
            (np.column_stack([u, u * z]), items[0][1]),
            recover(raw[4]),
        ]
    )
    flat = np.stack([read.combine(d, *b.T, r, mean) for b, r in items])
    scores = np.stack([read.base.unpack(x) for x in flat])
    bits, roles = (np.stack(v) for v in zip(*items, strict=True))
    return scores, bits.astype(np.int8), roles


def report():
    source = io.load(read.DEST, PINS[6942])
    mean = io.load(data.DEST, PINS[6948])["mean"]
    raw = []
    for n, m in enumerate(data.MODELS, 6949):
        params = tuple(source[m + k] for k in ("Center", "Scale", "Weight"))
        raw.append(raw_outputs(io.load(data.file(n, m), PINS[n]), params))
    score, bits, role = (
        np.stack(x) for x in zip(*(predict(a, mean) for a in raw), strict=True)
    )
    return {
        "run": 6954,
        "registration": REG,
        "sources": [PINS[n] for n in (6942, 6948, 6949, 6950)],
        "methods": METHODS,
        "layout": "Raw planes with final role by model, method (early additive, early adjusted, final additive, final adjusted, early off), row and output. Same-order diagnostic keeps the first role like R6945. All others reverse display and d as well as both evidence signs.",
    }, {
        "raw": np.stack(raw),
        "score": score,
        "choice": read.vote(score),
        "sign": bits,
        "route": role,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
