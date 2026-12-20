"""R5806. Evaluate precommitted half-strength corrections and their controls."""

import re

import numpy as np
import rtm_regex_adaptive as task
import rtm_regex_adaptive_intervene as probes
import rtm_regex_adaptive_verify as replay
import rtm_regex_alert_score as base
from rtm_regex_adaptive_reply import LOCK

REG = "21689b4b8aea24d9e4e51414c0dd6a6c8d7dc720"
POST = (
    "5221be79b2948d33e36272de10d43ae5edb66ff0038db500b2054756dee15f38",
    "0515f4da78a9f948c2f14f815b8d64e0e855a66df3dde919cae0219af222f9a1",
)
DEST = task.DEST.with_name("rtm-autoresearch-5806-regex-adaptive.json")
RULES = base.RULES


def targets(n):
    fixtures = np.array(
        [
            [
                (r"^(?:cedar|elm)/[0-9]+$", f"cEdAr/{i}"),
                (r"\A[0-9]+\n^note\Z", f"{i}\nnote"),
            ]
            for i in range(n)
        ]
    )
    out = np.empty((n, 3, 2), np.uint8)
    for i, world, j in np.ndindex(out.shape):
        on = world > 0 if j == 0 else world == 2
        flags = (re.IGNORECASE | re.MULTILINE) if on else 0
        pattern, text = fixtures[i, j].tolist()
        out[i, world, j] = re.fullmatch(pattern, text, flags) is not None
    return fixtures, out


def analyze(loss):
    if loss.shape[2:4] != (len(task.ARMS), len(RULES)):
        raise ValueError("Missing registered alternative")
    x = base.analyze(loss)
    x["architecture"] = (x["gain"][:, :, task.PRIMARY_CONTROLS, 0] >= 0.001).all(-1)
    return x


def read_locked(v, obs):
    priors = []
    updates = []
    for i, name in enumerate(probes.NAMES):

        def read(number, sha, name=name):
            return task.load(
                DEST.with_name(f"rtm-autoresearch-{number}-regex-adaptive-{name}.json"),
                sha,
            )

        pre = read(5803, probes.LOCKS[i])
        post = read(5805, POST[i])
        replay.verify(v, pre, False)
        replay.verify(v, post, True)
        np.testing.assert_allclose(
            post["recovered"], post["conditional"][:, :, [0, 7]], atol=1e-8, rtol=0
        )
        np.testing.assert_array_equal(pre["actions"], obs["actions"][i])
        priors.append(pre["belief"])
        updates.append(np.moveaxis(post["conditional"], 1, -1))
    prior, post = np.stack(priors), np.stack(updates)
    for j in task.DIRECT:
        for arr in (prior, post):
            np.testing.assert_allclose(arr[0, :, j], arr[1, :, j], atol=1e-8, rtol=0)
        np.testing.assert_array_equal(obs["actions"][0, :, j], obs["actions"][1, :, j])
    return prior, post


def report():
    v = task.load(task.DEST, task.INPUT)
    obs = task.load(probes.DEST, LOCK)
    prior, post = read_locked(v, obs)
    h, law, cut, order = task.held()
    np.testing.assert_array_equal(h[order], v["test"])
    questions, truth = targets(task.N)
    np.testing.assert_array_equal(truth, obs["answers"])
    if set(questions[:, :, 1].flat) & set(obs["tests"][:, :, 1].flat):
        raise ValueError("Repeated target input")
    f, loss, fee = base.evaluate(
        prior, post, obs["actions"], obs["selected"], obs["answers"], truth, law[order]
    )
    for k in (14, 15):
        np.testing.assert_allclose(f[:, :, k, 0], f[:, :, k, -1], rtol=0, atol=1e-12)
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
            "run": 5806,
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
            "controls": task.PRIMARY_CONTROLS,
            "mean": avg.tolist(),
            "architecture": stats["architecture"].tolist(),
            "choice": stats["choice"].tolist(),
            "update": stats["update"].tolist(),
            "axes": "loss=model,development sample,arm,rule,original row; forecast appends world and target; rates=model,sample,arm,action; gain=alternative minus main; family=[0.18 fixed,0.18 switch,1.7 fixed,1.7 switch]",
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
