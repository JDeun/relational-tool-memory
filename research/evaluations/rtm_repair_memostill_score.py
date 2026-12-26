"""R8354. Only open the first answer and its follow-up after the freezes."""

import numpy as np
import rtm_repair_memostill_policy as h
from rtm_repair_memopair_observe import ask
from rtm_repair_memostill_metrics import main

p, io, PINS = h.p, h.io, h.PINS
DEST = p.file(8354, "score")
LOCK = "596b75b34fc5444f34a61ca79efb850b019e1431664480dcf77aa532234b1328"
COMMIT = "7f403814b393f9edf8051a8d92de3a4b5d976b1c"


def observe(s, v, a, caller=ask):
    # Map only the scorer's randomized request IDs to the recorded local
    # validator transport and lane for this language, wording family and rule.
    group, kind = divmod(p.order(), 8)
    index = np.arange(128, 256)
    lookup = np.full((16, 8), -1, dtype=int)
    lookup[s["group"][index], s["kind"][index]] = index
    rows = lookup[8 * (group // 16) + group % 8, kind]
    if np.any(rows < 128):
        raise ValueError("Unknown validator")
    bits = v["bits"][128:]
    h.eq(s["kind"][rows], kind)
    h.eq(v["language"][128:], group // 16)
    reply, keep = caller(s, rows, bits, a["choice"])
    second, other = caller(s, rows, bits, a["follow"][np.arange(256), reply])
    target = p.p.p.old.old.answers(bits, kind)
    rule = kind ^ 1
    h.eq(a["resolved"][np.arange(256), reply, second], rule)
    h.eq(target, h.table()[rule[:, None], a["states"]])
    h.eq(keep.sum(-1), 7)
    h.eq((keep & other).sum(-1), 6)
    h.eq(target[~keep], reply)
    h.eq(target[~other], second)
    return {
        "group": group,
        "reply": reply,
        "second": second,
        "keep": keep,
        "rule": rule,
        "target": target,
        "transport": s["transport"][rows],
        "lane": s["lane"][rows],
    }


def evaluate(a, z, j):
    current = a["actions"][j, np.arange(256), z["reply"]]
    hits = current == z["target"][..., None]
    success = (hits | ~z["keep"][..., None]).all(axis=1)
    return {"success": success, **main(success, z["group"], a["preserved"][j])}


def report():
    import rtm_repair_memostillbound_policy as bound
    import rtm_repair_memostillbudget_policy as budget
    import rtm_repair_memostillhint_policy as hint
    import rtm_repair_memostillprobe_policy as diagnosis
    import rtm_repair_memostillscale_policy as scale
    import rtm_repair_memostilltrust_policy as trust

    for n, path, digest in (
        (8353, h.DEST, LOCK),
        (
            8356,
            trust.DEST,
            "228cf19110ae6ddf8b9468cfd6e3bec3a1f2c71a4c9d5366e76df5b302bab811",
        ),
        (
            8359,
            budget.DEST,
            "7b3e565eeb87c3eb561e94e4e1bd4e7b289fc4b3bce9dc6a4ee7a03b3cb1c29a",
        ),
        (
            8365,
            diagnosis.DEST,
            "899daccfb64ec06772b856c9ea52b57e953091394266fff3de2839f8bb0c0f60",
        ),
        (
            8368,
            scale.DEST,
            "1b078425bed9ceef10c4635a332e2956e86bd1f2293e7642331ea0a6108382b1",
        ),
        (
            8371,
            bound.DEST,
            "bf2882c1565731e15db2d8f4e57d1e1565f9c57113f98599ccca4939092b117c",
        ),
        (
            8374,
            hint.DEST,
            "3c5f557d8b8664050ec8f0438a955f4c6e48f2a0e08be513ef0c5f333e27d8ca",
        ),
    ):
        if PINS[n] != digest:
            raise ValueError("Unfrozen reader")
        io.load(path, digest)
    s = io.load(p.p.p.old.old.DEST, PINS[8167])
    v = io.load(p.DEST, PINS[8350])
    a = io.load(h.DEST, LOCK)
    z = observe(s, v, a)
    return {
        "run": 8354,
        "registration": p.REG,
        "sources": [
            PINS[n] for n in (8167, 8350, 8353, 8356, 8359, 8365, 8368, 8371, 8374)
        ],
        "commit": COMMIT,
        "freeze": LOCK,
        "arms": h.NAMES,
        "layout": "Only the first reply is used for one-check scores. The conditional follow-up is archived for budget comparisons. All seven hidden actions must be correct.",
    }, {**z, **h.stack([evaluate(a, z, j) for j in range(2)])}


if __name__ == "__main__":
    io.save(DEST, *report())
