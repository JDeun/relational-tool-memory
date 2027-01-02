"""R6065. Descriptive attribution of shifts to extra or withheld reuse."""

import numpy as np
import rtm_trace_suspend_score as score

plan = score.plan
feed = score.feed
io = score.io
PINS = score.PINS
DEST = feed.data.data.file(6065, "suspend-detail")
ARMS = plan.ARMS + ("uniformBoth", "hideOnly")


def attribute(choice, loss):
    """Split the savings of joint, per request, into mutually exclusive events."""
    extra = choice[:, :1] & ~choice
    withheld = ~choice[:, :1] & choice
    gap = loss - loss[:, :1]
    if np.any(gap[~(extra | withheld)]):
        raise ValueError("Shared decisions have different costs")
    mask = np.stack([extra, withheld], -1)
    count = mask.sum((-3, -2))
    contribution = (mask * gap[..., None]).sum(-2) / 384
    return count, contribution


def report():
    v = io.load(plan.DEST, PINS[6063])
    z = io.load(score.DEST, PINS[6064])
    choices = np.concatenate([v["choice"], v["bothAndHide"] < plan.CUT], 1)
    if np.isin(z["high"], [1, 2]).sum(-1).min() < 80:
        raise ValueError("Marginal check could be free")
    cost, rates, loss = score.old.evaluate(
        choices, z["reject"], z["high"], z["highBits"]
    )
    np.testing.assert_array_equal(cost[:, :16], z["pair"])
    np.testing.assert_array_equal(loss[:, :16], z["loss"])
    switches, contrib = attribute(choices, loss)
    np.testing.assert_allclose(contrib.sum(-1), cost - cost[:, :1], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(choices[:, :, 3, :, :17], choices[:, :, 4, :, :17])
    dynamics = []
    for i in range(2):
        belief = plan.audit.archived(i)[0]["queryPrior"][
            np.argsort(feed.order())
        ].reshape(5, feed.N, 24, 12)
        np.testing.assert_array_equal(belief[3, :, :17], belief[4, :, :17])
        dynamics.append(belief[..., 6:].sum(-1).mean(1))
    diff = choices[:, :, 4, :, 16:].mean(-1) - choices[:, :, 3, :, 16:].mean(-1)
    savings = cost - cost[:, :1]
    return {
        "run": 6065,
        "registration": feed.REG,
        "arms": ARMS,
        "sources": [PINS[n] for n in (6060, 6061, 6063, 6064)],
        "layout": "Exploratory. Last axis for switches and contribution: joint alone shares, other alone shares. Switches count groups, contribution is savings per request for each stream. Dormant, use and groupCost are averages by time.",
    }, {
        "switches": switches,
        "contribution": contrib,
        "dormant": np.stack(dynamics),
        "cost": cost.mean(-1),
        "delta": savings.mean(-1),
        "se": savings.std(-1, ddof=1) / np.sqrt(feed.N),
        "response": diff.mean(-1),
        "use": choices.mean(-2),
        "groupCost": loss.mean(-2),
        "rates": rates,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
