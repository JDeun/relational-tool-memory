"""R9122. Paired policy scores for the first equal-depth signed residual trial."""

import numpy as np
import rtm_repair_memodayreflect_data as data
from rtm_repair_memodayreflect_fit import labels


def grade(policy, truth, general):
    target = policy["direction"][0, :, :, None] * (2 * truth - 1) > 0
    hit = policy["pred"] == target
    paired = hit.reshape(3, 9, 2, 32, 8).sum((2, 4))
    hits = paired.sum(-1)
    both = hit.all(2).sum((-1, -2))
    same = (policy["pred"][:, :, 0] == policy["pred"][:, :, 1]).sum((-1, -2))
    diff = paired[:, :1] - paired
    draw = np.random.default_rng(912205).integers(32, size=(4096, 32))
    ci = np.moveaxis(
        np.quantile(diff[..., draw].sum(-1), [0.025, 0.975], axis=-1), 0, -1
    )
    restored = np.array_equal(policy["scores"][0], policy["scores"][2])
    stable = (
        general.shape == (24, 4)
        and not general[:, :2].any()
        and np.array_equal(general[:, 2], general[:, 3])
    )
    useful = (
        hits[0, 0] >= hits[0, 7] - 4
        and hits[0, 0] >= hits[0, 1] + 80
        and both[0, 0] >= 192
        and restored
        and stable
    )
    unique = ((hits[0, 0] - hits[0, 1:] >= 8) & (ci[0, 1:, 0] > 0)).all()
    return {
        "hits": hits,
        "both": both,
        "same": same,
        "ci": ci,
        "general": np.array(stable),
        "restored": np.array(restored),
        "useful": np.array(useful),
        "unique": np.array(unique),
    }


def report():
    return {
        "run": 9122,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9119, 9120, 9121)],
        "arms": data.ARMS,
        "seed": 912205,
        "layout": "Three phases. Overall hits, both tenants correct and same action. 95 percent paired policy intervals on internal minus comparator over 32 policies. Utility and superiority are separate gates.",
    }, grade(data.read(9121), labels(), data.read(9120)["general"])


if __name__ == "__main__":
    data.io.save(data.file(9122, "score"), *report())
