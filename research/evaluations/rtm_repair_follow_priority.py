"""R6337. Freeze all allocations for the two possible first replies."""

import json

import numpy as np
import rtm_repair_fifth_depend as dep
import rtm_repair_fifth_policy as earlier
import rtm_repair_fifth_switch as switch
import rtm_repair_follow_examples as ex
import rtm_repair_follow_fit as fit

policy = ex.policy
io = ex.io
PINS = ex.PINS
data = ex.data
DEST = data.file(6337, "priority")
FIRST = (0, 4, 5, 6, 7, 8, 9)
DIRECT = ("own", "direct", "subtract", "half")
SIG = earlier.sigmoid


def audits(z, t):
    count = np.stack([(z == v).sum(-1) for v in range(3)], -1)
    table = {tuple(a): p for a, p in zip(t["counts"], t["conditional"][1], strict=True)}
    prob = np.array([table[tuple(row)] for row in count.reshape(-1, 3)]).reshape(
        count.shape[:-1]
    )
    none, one, both = np.moveaxis(count, -1, 0)

    def ratio(n, d):
        return np.divide(n, d, out=np.full(n.shape, 0.5), where=d != 0)

    freq = np.stack([ratio(one, 2 * none + one), ratio(2 * both, one + 2 * both)], -1)
    return count, prob, freq


def direct_conf(u, trust):
    w = np.stack([trust, 1 - trust], -1)
    prob = []
    for factor in (0.0, 1.0, 0.5):

        def diff(k, u=u, factor=factor):
            return u[k][:, :, 0] - factor * u[k][:, :, 1]

        scale = np.sqrt((diff("devFeatures") ** 2).mean(0)).clip(1e-9)
        p = SIG(diff("features")[:, None, :] * u["link"] / scale)
        prob.append(np.einsum("nlc,shc->snlh", p, w))
    return np.stack(prob, 1)


def report():
    a = io.load(data.DEST, PINS[6328])
    p = io.load(policy.DEST, PINS[6333])
    z = io.load(ex.DEST, PINS[6334])
    b = io.load(policy.scope.previous.train.DEST, PINS[6274])
    t = io.load(switch.DEST, PINS[6324])
    count, prob, freq = audits(z["testAudits"], t)
    r, c, h, _ = z["testRows"].transpose(2, 0, 1)
    scores = p["scores"].astype(float)
    scale = np.sqrt((scores**2).mean((-3, -2, -1))).clip(1e-9)
    scale[:, :, [0, 2, 3, 8, 9]] = 1.0
    conf = SIG(abs(scores) / scale[..., None, None, None])
    choice = p["choice"][:, :, :, r, c, h]
    learned = []
    priors = []
    for i, name in enumerate(policy.NAMES):
        raw, u = policy.models(i, name)
        path = data.file(6335 + i, "fit-" + name)
        v = io.load(path, PINS[6335 + i])
        meta = json.loads(path.read_text())
        if (
            tuple(meta["arms"]) != fit.ARMS
            or tuple(m["seed"] for m in meta["details"]) != ex.SEEDS
        ):
            raise ValueError("Wrong policy")
        if (
            v["ordinary_flipCount"][:, 1].any()
            or v["ordinary_maxLogit"][:, 1].max() > 0.001
        ):
            raise ValueError("General control failed")
        if any(
            m["live"][0] != 24
            or m["live"][1] > 0.001
            or m["gap"] > 0.001
            or m["ratio"] > 0.10001
            or m["restored"] != 8192
            for m in meta["details"]
        ):
            raise ValueError("Bad restoration or full forward")
        for j in range(2):
            _, (_, x, shape) = fit.prepare(
                z,
                a["cases"],
                io.load(earlier.old.DEST, PINS[6309])["scores"][i, j, 0],
                scores[i, j, 0],
                j,
            )
            for idx, arm in enumerate(("linear", "tanh")):

                def linear(y, key="", idx=idx, v=v, j=j):
                    return (
                        y @ v[f"ext{idx}_{key}weight"][j].T
                        + v[f"ext{idx}_{key}bias"][j]
                    )

                inputs = x.numpy().astype(float)
                logit = (
                    linear(inputs)
                    if not idx
                    else linear(np.tanh(linear(inputs, "0.")), "2.")
                )
                np.testing.assert_allclose(
                    logit.reshape(shape), v["priority"][j, idx + 1], atol=2e-5, rtol=0
                )
        ref = policy.margin(raw["logits"][:96].astype(float).reshape(48, 2, 2))
        np.testing.assert_allclose(
            policy.margin(v["logits"]) - ref[r][..., None],
            v["priority"][:, 0],
            atol=1e-9,
            rtol=0,
        )
        learned.append(v["priority"])
        direct = direct_conf(u, b["probability"][:, 0])[:, :, r, c, h]
        own = conf[i][:, :, r, c, h]
        priors.append(
            np.stack(
                [
                    np.concatenate(
                        [
                            own[:, k, None],
                            np.where(choice[i, :, k, None] == 0, direct, 1 - direct),
                        ],
                        1,
                    )
                    for k in FIRST
                ],
                1,
            )
        )
    priors = np.stack(priors)
    learned = np.stack(learned)
    if (
        learned.shape != (2, 2, 3, 4, 256, 4, 2)
        or priors.shape != (2, 2, 7, 4, 256, 4)
        or not np.isfinite(learned).all()
    ):
        raise ValueError("Alignment")
    return {
        "run": 6337,
        "registration": data.REG,
        "sources": [
            PINS[k]
            for k in (
                6274,
                6309,
                6324,
                6328,
                6329,
                6330,
                6331,
                6332,
                6333,
                6334,
                6335,
                6336,
            )
        ],
        "models": policy.NAMES,
        "first": [policy.ARMS[k] for k in FIRST],
        "direct": DIRECT,
        "learned": fit.ARMS,
        "layout": "First choices by model, seed, first method, group and item. Learned scores for the joint first choice by model, seed, policy, condition, group, item, reply. Low and high risks add a confidence-rule axis after first method. Switch mixes allocations, not raw scores.",
    }, {
        "choice": choice[:, :, FIRST],
        "learned": learned,
        "count": count,
        "switch": prob,
        "frequency": freq,
        "low": dep.posterior(priors, 0.0625),
        "high": dep.posterior(priors, 0.125),
        "confidence": priors,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
