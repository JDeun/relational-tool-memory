"""R5798. Score held-out alert resolution after freezing both post-query readouts."""

import re

import numpy as np
import rtm_regex_alert as task
import rtm_regex_alert_intervene as probes
import rtm_regex_alert_verify as replay
from rtm_regex_alert_reply import LOCK

REG = "85e86cb0a689cb32090f66b4ef17b2ed3c532646"
POST = (
    "3c9870af783ac2e5077d77372bfdc01bb1a9a6476a04368b4cc7320044e6668b",
    "d30d7c436b66055705ffd974090b21aab8842d6979b44df66090619233cca774",
)
DEST = task.DEST.with_name("rtm-autoresearch-5798-regex-alert.json")
RULES = ("choose", "skip", "past", "current", "noRewrite")


def targets(n):
    # Neither the training data nor audit calls use these expressions or texts.
    fixtures = np.array(
        [
            [
                (r"^hazel[_-]([0-9]+)$", f"HaZeL_{i}"),
                (r"^box:.+:[0-9]+$", f"box:A\nB:{i}"),
            ]
            for i in range(n)
        ]
    )
    out = np.zeros((n, 3, 2), np.uint8)
    for row, world, j in np.ndindex(out.shape):
        on = world > 0 if j == 0 else world == 2
        flags = (re.IGNORECASE | re.DOTALL) if on else 0
        pattern, text = fixtures[row, j].tolist()
        out[row, world, j] = int(re.fullmatch(pattern, text, flags) is not None)
    return fixtures, out


def predict(prior, post, actions, selected):
    """Return the two probabilities from just one bit, -1 when skipped."""
    if not (
        selected.shape == (*actions.shape, 3)
        and post.shape == (*actions.shape, 2)
        and prior.shape == (*actions.shape, 3)
        and np.isin(actions, [0, 1, 2]).all()
        and np.isin(selected, [0, 1, -1]).all()
        and ((selected == -1) == (actions == 0)[..., None]).all()
    ):
        raise ValueError("Invalid action or feedback")
    e, _, c = np.moveaxis(prior, -1, 0)
    pe, pc = np.moveaxis(post, -1, 0)
    past = actions[..., None] == 1
    now = actions[..., None] == 2
    bit = selected.astype(float)
    old = np.where(
        past, bit, np.where(now, 1 - (1 - bit) * pe[..., None], 1 - e[..., None])
    )
    new = np.where(now, bit, np.where(past, bit * pc[..., None], c[..., None]))
    return np.stack([old, new], axis=-1)


def evaluate(prior, post, actions, selected, replies, target, law):
    before = prior[..., [0, 2]]
    original = before / (before + prior[..., 1:2])
    if not np.array_equal(selected, probes.route(actions, replies)):
        raise ValueError("Observed intervention does not match policy")
    forecasts = []
    costs = []
    paid = []
    for j, rule in enumerate(RULES):
        a = actions if j in (0, 4) else np.full_like(actions, j - 1)
        observed = selected if j in (0, 4) else probes.route(a, replies)
        f = predict(prior, original if j == 4 else post, a, observed)
        price = task.FEE * (a != 0)
        brier = ((f - target) ** 2).mean(-1)
        forecasts.append(f)
        costs.append((brier * law).sum(-1) + price)
        paid.append(price)
    return (
        np.stack(forecasts, axis=-4),
        np.stack(costs, axis=-2),
        np.stack(paid, axis=-2),
    )


def analyze(loss):
    if not np.isfinite(loss).all():
        raise ValueError("Nonfinite loss")
    core = loss[:, :, 0, 0]
    gap = loss - core[:, :, None, None, :]
    strata = gap.reshape(*gap.shape[:-1], 4, -1)
    se = np.sqrt(strata.var(axis=-1, ddof=1).sum(-1) / strata.shape[-1]) / 4
    gain = gap.mean(-1)
    architecture = (gain[:, :, 1:, 0] >= 0.001).all(-1)
    choice = (gain[:, :, 0, 1:4] >= 0.001).all(-1)
    update = gain[:, :, 0, 4] >= 0.001
    return {
        "gain": gain,
        "se": se,
        "architecture": architecture,
        "choice": choice,
        "update": update,
    }


def report():
    v = task.load(task.DEST, replay.INPUT)
    obs = task.load(probes.DEST, LOCK)
    priors = []
    updated = []
    for i, name in enumerate(probes.NAMES):

        def read(number, sha, name=name):
            return task.load(
                DEST.with_name(f"rtm-autoresearch-{number}-regex-alert-{name}.json"),
                sha,
            )

        pre = read(5795, probes.LOCKS[i])
        post = read(5797, POST[i])
        replay.verify(v, pre, False)
        replay.verify(v, post, True)
        assert post["restored"].max() <= 1e-8 and post["changed"].min() > 0
        np.testing.assert_array_equal(pre["actions"], obs["actions"][i])
        priors.append(pre["belief"])
        updated.append(np.moveaxis(post["conditional"], 1, -1))
    prior, post = np.stack(priors), np.stack(updated)
    for j in (3, 4, 5, 7):
        for arr in (prior, post):
            # Independently fitted on different CPUs. Choices must still be identical.
            np.testing.assert_allclose(
                arr[0, :, j], arr[1, :, j], atol=replay.TOL, rtol=0
            )
        np.testing.assert_array_equal(obs["actions"][0, :, j], obs["actions"][1, :, j])
    h, law, cut, order = task.held()
    np.testing.assert_array_equal(h[order], v["test"])
    questions, truth = targets(task.N)
    np.testing.assert_array_equal(truth, obs["answers"])
    f, loss, fee = evaluate(
        prior, post, obs["actions"], obs["selected"], obs["answers"], truth, law[order]
    )
    np.testing.assert_allclose(f[:, :, 7, 0], f[:, :, 7, -1], rtol=0, atol=1e-12)
    inverse = np.argsort(order)
    novel = v["novel"][inverse]
    loss = loss[..., inverse]
    stats = analyze(loss)
    avg = loss.mean(-1)
    family = loss.reshape(*loss.shape[:-1], 4, -1).mean(-1)
    sub = loss[..., novel].mean(-1)
    rates = np.stack([(obs["actions"] == j).mean(-1) for j in range(3)], axis=-1)
    return (
        {
            "run": 5798,
            "registration": task.REG,
            "lock": REG,
            "names": probes.NAMES,
            "seeds": task.TRAIN,
            "sources": POST,
            "interventions": LOCK,
            "arms": task.ARMS,
            "rules": RULES,
            "newCalls": truth.size,
            "novel": int(novel.sum()),
            "fee": task.FEE,
            "mean": avg.tolist(),
            "architecture": stats["architecture"].tolist(),
            "choice": stats["choice"].tolist(),
            "update": stats["update"].tolist(),
            "axes": "loss=model,development sample,arm,rule,original row; forecast appends world and target; rates=model,sample,arm,action; gain=alternative minus main; family=[0.35 fixed,0.35 switch,2 fixed,2 switch]",
        },
        {
            "loss": loss,
            "means": avg,
            "novel": sub,
            "mask": novel,
            "family": family,
            "rates": rates,
            "law": law,
            "cut": cut,
            "order": order,
            "forecast": np.take(f, inverse, axis=-3),
            "tests": questions[inverse],
            "truth": truth[inverse],
            "price": fee[..., inverse],
            **stats,
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    task.save(DEST, *report())
