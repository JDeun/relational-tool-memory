"""R8988. Contradictory histories have equal likelihood under the two old sources."""

import numpy as np
import rtm_repair_memodayorderless_data as data
import torch
from rtm_repair_memodayalignment_extra import analytical, states
from rtm_repair_memodayalignment_layer import Router
from rtm_repair_memodaycohort_fit import restore


def correct(p, x):
    mask = (x[..., 0] != x[..., 1]) & (x[..., 3] == 0)
    return np.where(mask, 0.5, p), mask


@torch.no_grad()
def decide(ep, obs):
    router = Router(restore(ep, "full"), float(ep["coefficient"])).eval()
    x = states(obs)

    def score(x):
        router.write(x)
        return torch.sigmoid(router().double()).cpu().numpy()

    p = score(x)
    rev = score(x[..., [1, 0, 2, 3, 4]])
    fixed, mask = correct(p, x)
    fixed_rev, _ = correct(rev, x)
    a = analytical(obs)[0]
    np.testing.assert_allclose(a[mask], 0.5, atol=1e-12, rtol=0)
    return {
        "prob": np.stack([p, rev, fixed, fixed_rev, a], axis=2).reshape(3, -1, 5, 64),
        "mask": mask.reshape(3, -1, 64),
    }


def report():
    import rtm_repair_memodayalignment_data as prev

    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        rows = decide(prev.read(8974), data.read(8987))
    finally:
        torch.set_num_threads(before)
    return {
        "run": 8988,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8974, 8987)],
        "arms": data.ARMS,
        "layout": "Regime, world, arm, policy. Forced tie only under conflicting old votes without any fresh receipt. History reversal on all addresses at once. No target.",
    }, rows


if __name__ == "__main__":
    data.io.save(data.file(8988, "policy"), *report())
