"""R7822. Freeze inputs, training examples and arithmetic memory queries."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "21e98ae89677e83bef4660fc3db0d88204e57338"
MODELS = ("qwen", "gemma")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memocalc-{label}.json"


DEST = file(7822, "data")


def cases():
    import rtm_repair_memocalc_first as a
    import rtm_repair_memocalc_second as b

    return (*a.pairs(), *b.pairs())


def capture(items):
    runs = []
    reversed_order = []
    groups = []
    for i, (name, purposes, fn, h, p, q, expected) in enumerate(items):
        if len(set(purposes)) != 2 or len(h) != len(q) or len(h) != len(p):
            raise ValueError("Ambiguous description or arity")
        if not all(type(k) is int and k > 0 for u in (h, p, q) for k in u):
            raise ValueError("Invalid inputs")
        outputs = [tuple(f(*x) for f in fn) for x in (h, p, q)]
        ans = sum(outputs, ())
        if ans != expected or not all(type(y) is int for y in ans):
            raise ValueError(f"Wrong calculations at {i}")
        if (ans[0] == ans[1]) != (i % 4 == 0) or ans[2] == ans[3] or ans[4] == ans[5]:
            raise ValueError(f"Wrong ambiguity at {i}")
        reversed_order.append((ans[0] - ans[1]) * (ans[4] - ans[5]) < 0)
        groups.append(name)
        runs.append(
            [
                (repr(u), repr(a), repr(b))
                for u, (a, b) in zip((h, p, q), outputs, strict=True)
            ]
        )
    runs = np.asarray(runs)
    if (
        runs.shape != (64, 3, 3)
        or len(set(runs[..., 0].flat)) != 192
        or sum(reversed_order) != 24
    ):
        raise ValueError("Bad inputs or order")
    if (
        len(set(groups)) != 16
        or not (np.array(groups).reshape(16, 4) == np.array(groups)[::4, None]).all()
    ):
        raise ValueError("Bad group assignment")
    return {
        "runs": runs,
        "groups": np.asarray(groups),
        "purposes": np.array([r[1] for r in items]),
        "reversedOrder": np.asarray(reversed_order),
    }


def report():
    import rtm_repair_memocalc_feature as features
    import rtm_repair_memoeditmap_data as old
    import rtm_repair_memofield_data as prior

    d = io.load(prior.DEST, PINS[7804])
    m = io.load(old.DEST, PINS[7771])
    training = features.train(d["runs"])
    panel = capture(cases())
    if set(panel["runs"][..., 0].flat) & set(d["runs"][..., 0].flat):
        raise ValueError("Training input repeated")
    holdout = features.test(panel["runs"])
    if set(training["trainText"]) & set(holdout["testText"].flat):
        raise ValueError("Prompt overlap")
    return {
        "run": 7822,
        "registration": REG,
        "sources": [PINS[7771], PINS[7804]],
        "layout": "Test dimensions: tool, version, history H/P/J/F, display order. Individual features first, followed by three triplets of arithmetic support. Only observed outputs and query alternatives enter prompts.",
    }, dict(**panel, **training, **holdout, coef=m["coef"], general=d["general"])


if __name__ == "__main__":
    io.save(DEST, *report())
