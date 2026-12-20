"""R5834. Test adjusted posteriors, unchanged controls and prior per-batch caps."""

import numpy as np
import rtm_failure_log_penalty as penalty

io, task, mix = penalty.io, penalty.budget, penalty.mix
SEED = 583302
LOCK = "14a94ea7f7f53317969f1f9ab0555f802b8f4d8b"
REG = penalty.REG
FIT = "c3e6d1c1f7a4d8c47b8018bc6c82f6cd4f0033c4f2d6ada0f408e50419a8c89d"
DEST = io.ROOT / "rtm-autoresearch-5834-failure-log-adjusted.json"
ARMS = (
    tuple("adjusted_" + k for k in mix.ARMS)
    + mix.ARMS
    + ("bounded_interaction", "bounded_integrated")
)


def prices():
    d = io.load(penalty.DEST, FIT)
    for i in np.ndindex(d["pick"].shape):
        if d["prices"][i] != penalty.LAM[penalty.choose(d["costs"][i])]:
            raise ValueError("Price grid changed")
    return d["prices"]


def options(x, table, amount):
    prior = penalty.base.single.task.prior(x["history"].reshape(-1, 12)).reshape(
        -1, 8, 3
    )
    ones = np.ones(len(prior))
    for (j, a), c in mix.policies(x, table):
        adj = penalty.adjust(prior, c, amount[j, a])
        yield (j, a), adj, adj["pay"], ones
        yield (j, 19 + a), c, c["pay"], ones
        if a in (0, 18):
            hard = task.optimize(prior, c)
            yield (j, 38 + int(a == 18)), c, hard["pay"], hard["weight"]


def replay(x, table, amount):
    prior = penalty.base.single.task.prior(x["history"].reshape(-1, 12)).reshape(
        -1, 8, 3
    )
    indices = mix.plan.kern.encode(x["flags"])
    answer = []
    for j in (0, 1):
        p = table[j][:, x["tool"], indices]
        r, w = mix.hypotheses(x["flags"], p, 0)
        c = penalty.adjust(prior, mix.combine(prior, x["log"], r, w), amount[j, 0])
        answer.append(c)
    return answer


def correction(x, table, amount):
    ledger = {k: v.copy() for k, v in x.items()}
    clean = replay(ledger, table, amount)
    ledger["flags"][:, -1] ^= True
    damaged = replay(ledger, table, amount)
    ledger["flags"][:, -1] = x["flags"][:, -1]
    corrected = replay(ledger, table, amount)
    for a, b in zip(clean, corrected, strict=True):
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])
    return np.array(
        [(a["pay"] != b["pay"]).sum() for a, b in zip(clean, damaged, strict=True)]
    )


def report():
    amount = prices()
    x, _ = mix.plan.blind.generate(SEED)
    for seed in (582102, mix.SEED, task.SEED):
        other, _ = mix.plan.blind.generate(seed)
        if set(map(bytes, x["history"])) & set(map(bytes, other["history"])):
            raise ValueError("Repeated batch")
    table = mix.plan.read()
    changed = correction(x, table, amount)
    shape = (2, len(ARMS), len(x["tool"]))
    buy = np.zeros(shape, bool)
    w = np.empty(shape)
    post = np.empty(shape)
    seen = set()
    for idx, c, choice, weight in options(x, table, amount):
        if idx in seen:
            raise ArithmeticError("Duplicated decision")
        seen.add(idx)
        buy[idx], w[idx], post[idx] = choice, weight, c["posterior"]
    if len(seen) != 2 * len(ARMS):
        raise ArithmeticError("Missing decision")
    return (
        {
            "run": 5834,
            "registration": REG,
            "lock": LOCK,
            "fit": FIT,
            "arms": ARMS,
            "seed": SEED,
            "changedChecks": changed.tolist(),
            "restored": 0,
            "axes": "pay,weight,posterior=model,arm,batch; first 19 adjusted, next 19 unchanged, last 2 capped",
        },
        {**x, "pay": buy, "weight": w, "posterior": post},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
