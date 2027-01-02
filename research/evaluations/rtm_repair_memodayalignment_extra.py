"""R8974. Estimate a single coefficient from only the previous training split."""

import numpy as np
import rtm_repair_memodayalignment_data as data
import rtm_repair_memodaycohort_data as training
import torch
from rtm_repair_memodayalignment_layer import Router, feature, fit
from rtm_repair_memodaycohort_fit import features, restore
from rtm_repair_memodaycohort_layer import make_state
from rtm_repair_memodaymigration_policy import posterior, priors


def states(obs, t=3):
    a = obs["actions"][..., :t]
    batch = a.shape[:-1]
    history = np.broadcast_to(obs["history"].reshape(-1, 8, 8, 2, 3), (*batch, 8, 2, 3))
    c = np.broadcast_to(obs["changed"].reshape(-1, 8, 8), (*batch, 8))
    return make_state(history, c, a, obs["observed"][..., :t, :])


def analytical(obs):
    actions = obs["actions"]
    y = obs["observed"][..., 1] == obs["observed"][..., 2]
    return np.stack(
        [
            np.stack([posterior(prior, a, v) for a, v in zip(actions, y, strict=True)])
            for prior in priors(obs["history"], obs["changed"])
        ]
    )


@torch.no_grad()
def compute(bench, w, obs):
    net = restore(w, "full")
    x = torch.from_numpy(features(bench))
    y = torch.from_numpy(bench["y"].reshape(x.shape[:-1]))
    coeff = fit(net(x), feature(x), y)
    router = Router(net, coeff)
    x = torch.from_numpy(states(obs))
    router.write(x)
    logits = torch.stack([router(mode) for mode in ("off", "full", "aligned")])
    rng = np.random.default_rng(897304)
    return {
        k: v for k, v in w.items() if k.startswith("full_") and k != "full_loss"
    } | {
        "coefficient": np.array(float(coeff)),
        "cpuLogits": logits.numpy(),
        "analytical": analytical(obs),
        "order": np.stack([rng.permutation(6) for _ in range(8)]),
    }


def report():
    return {
        "run": 8974,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8968, 8969, 8973)],
        "seed": 897304,
        "layout": "Frozen encoder and decoder. Added coefficient trained on 8968 only. CPU reference logits for off, full and aligned and two analytical posteriors under the same observations. Execution order per block.",
    }, compute(training.read(8968), training.read(8969), data.read(8973))


if __name__ == "__main__":
    data.io.save(data.file(8974, "extra"), *report())
