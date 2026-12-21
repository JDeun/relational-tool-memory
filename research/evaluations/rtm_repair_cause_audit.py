"""R6375. Distinguish recovery of a direction from identification of the cause."""

import numpy as np
import rtm_repair_cause_score as score
from rtm_repair_dual_verify import features

io = score.io
policy = score.policy
plan = score.plan
data = score.data
PINS = score.PINS
DEST = data.file(6375, "audit")


def report():
    a = io.load(data.DEST, PINS[6364])
    p = io.load(plan.DEST, PINS[6367])
    z = io.load(policy.observe.DEST, PINS[6368])
    r = io.load(policy.DEST, PINS[6371])
    s = io.load(score.DEST, PINS[6373])
    obs, hidden = plan.world(plan.TEST)
    actual = (hidden["mask"][:, None] == plan.TERMS).all(-1) & (
        hidden["base"][:, None] == plan.BASE
    )
    actual[hidden["group"] == 3] = False
    cause = []
    support = []
    for i, weights in enumerate(p["probs"]):
        viable = plan.TRIAL[z["actions"][i]] == z["reply"][i, :, None]
        mass = weights * viable
        best = mass >= mass.max(-1, keepdims=True) - 1e-12
        hit = (best & actual).sum(-1) / best.sum(-1)
        cause.append(hit.reshape(6, 4, 64).mean((0, 2)))
        support.append(viable.sum(-1))
    outputs = []
    for i, name in enumerate(policy.NAMES):
        raw, u = policy.models(i, name)
        train = io.load(data.dev.file(6294 + i, name), PINS[6294 + i])
        for val, dev, key in ((train, True, "devFeatures"), (raw, False, "features")):
            f, _ = features(a, val, dev)
            np.testing.assert_allclose(f, u[key], atol=1e-10, rtol=0)
        for j in range(2):
            sample = (3, 60)[j]
            index = a["family"][:, None] * 256 + 64 * np.arange(4) + sample
            x = (u["features"] / u["scale"]).clip(-3, 3)
            signed = x[:, None] * z["channels"][j, index, :2, None]
            delta = signed.reshape(48, 4, 12) @ u["matrix"][j]
            delta /= np.maximum(np.linalg.norm(delta, axis=-1, keepdims=True), 1)
            np.testing.assert_allclose(delta, u["snapshot"][j], atol=3e-6, rtol=0)
        outputs.append(u["ordinary_flipCount"])
    target = s["truth"].reshape(-1)
    # A calibrated source vote inverts after evidence that it is unreliable.
    episode = obs["episode"]
    calibrated = episode ^ (obs["count"] < 2)
    single = np.where(obs["count"] == 2, 0.5, (calibrated == target).astype(float))
    change = (r["choice"][:, :, 0] != r["choice"][:, :, 4]).mean((2, 4))
    return {
        "run": 6375,
        "registration": data.REG,
        "sources": [
            PINS[k]
            for k in (6294, 6295, 6364, 6365, 6366, 6367, 6368, 6369, 6370, 6371, 6373)
        ],
        "layout": "Most probable full cause and polarity, ties uniform. Last conjunction is out of class so full identification is impossible. Episode adjusted only for source audits, ties half. Intervention receipt corruption is evaluated independently from general path bypass.",
    }, {
        "cause": np.stack(cause),
        "support": np.stack(support),
        "episode": (episode == target).reshape(6, 4, 64).mean((0, 2)),
        "source": single.reshape(6, 4, 64).mean((0, 2)),
        "changed": change,
        "ordinary": np.stack(outputs),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
