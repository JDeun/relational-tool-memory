"""R5837. Integrate a frozen policy over both equally likely order responses."""

import numpy as np
import rtm_failure_log_independent as fresh
import rtm_failure_log_transfer_score as check

task, io = fresh.chosen, fresh.io
mix, base = task.mix, task.penalty.base
REG = fresh.REG
LOCK = "2bfb93562cb87308dcd7b0e1fa507f83900af86d"
SOURCE = "1bee4a470f3b35d634183e54cd81d7692015071b0f743cbebe2ef371759348d6"
DEST = io.ROOT / "rtm-autoresearch-5837-failure-log-null-score.json"
IDS = (0, 7, 18, 32, 35)
ARMS = tuple(task.ARMS[j] for j in IDS)


def branch(law, p):
    # On a null log, the generating distribution is independent of its symbol.
    cost = base.actual(law, p)
    choices = base.single.task.choose(p)
    targets = np.broadcast_to(base.single.task.PAIRS, (*choices.shape, 3, 2))
    reply = np.where(
        choices[..., None] == 0,
        2,
        np.where(choices[..., None] == 1, targets[..., 0], targets[..., 1]),
    )
    verified = check.integrate(law, p, choices, reply, targets, np.zeros(len(p), bool))
    np.testing.assert_allclose(cost, verified, atol=1e-12, rtol=0)
    return cost


def evaluate(law, c):
    skip = branch(law, c["mixed"])
    # Weight orientation by its true probability, not the learner's posterior.
    check_cost = (branch(law, c["yes"]) + branch(law, c["no"])) / 2 + base.fee / 8
    return np.where(c["pay"], check_cost, skip)


def analyze(loss):
    if loss.shape != (2, len(IDS), fresh.N) or not np.isfinite(loss).all():
        raise ValueError("Incomplete replication")
    gap = loss - loss[:, 4:5]
    harm = gap.mean(-1)
    se = gap.std(-1, ddof=1) / np.sqrt(fresh.N)
    bound = harm + 3 * se
    passed = (bound[:, 0] <= 0.001) & (harm[:, 3] > 0) & (harm[:, 0] <= harm[:, 3] / 2)
    paired = loss[:, 1] - loss[:, 0]
    return {
        "test": loss.mean(-1),
        "harm": harm,
        "se": se,
        "upper": bound,
        "passed": passed,
        "memoryGain": paired.mean(-1),
        "memorySE": paired.std(-1, ddof=1) / np.sqrt(fresh.N),
    }


def report():
    x = io.load(fresh.DEST, SOURCE)
    again, law = fresh.generate()
    for k in x:
        np.testing.assert_array_equal(x[k], again[k])
    price = task.prices()
    prior = base.single.task.prior(x["history"].reshape(-1, 12)).reshape(-1, 8, 3)
    table = mix.plan.read()
    p = table[:, :, x["tool"], mix.plan.kern.encode(x["flags"])]
    loss = np.empty((2, len(IDS), fresh.N))
    pay = np.empty_like(loss, dtype=bool)
    for j, k in np.ndindex(2, len(IDS)):
        arm = IDS[k] % 19
        rates, w = mix.hypotheses(x["flags"], p[j], arm)
        c = mix.combine(prior, x["log"], rates, w)
        if IDS[k] < 19:
            c = task.penalty.adjust(prior, c, price[j, arm])
        loss[j, k] = evaluate(law, c)
        pay[j, k] = c["pay"]
    np.testing.assert_allclose(
        loss[0, [1, 2, 4]], loss[1, [1, 2, 4]], rtol=0, atol=1e-12
    )
    stats = analyze(loss)
    stats["rate"] = pay.mean(-1)
    return (
        {
            "run": 5837,
            "registration": REG,
            "lock": LOCK,
            "source": SOURCE,
            "fit": task.FIT,
            "arms": ARMS,
            "models": mix.plan.MODELS,
            "bothPass": bool(stats["passed"].all()),
            "axes": "loss and pay=model,arm,batch; upper=mean paired null excess plus three SE; memoryGain=noWrite minus primary",
            **{key: x.tolist() for key, x in stats.items()},
        },
        {"loss": loss, "pay": pay, "law": law, **stats},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
