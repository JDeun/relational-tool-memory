"""R9073. Distinguish invalid links prevented from answer correctness."""

import numpy as np
import rtm_repair_memodayanchorvote_data as anchor
import rtm_repair_memodayproofbudget_data as data


def grade(pol, plan, target):
    ids = pol["ids"]
    wrong = (ids >= 0) & (ids != np.arange(64)[:, None])
    stopped = pol["blocked"]
    if np.any(stopped & ~wrong[:, None]):
        raise ValueError("Rejected a true or unused link")
    prevented = stopped.sum((-1, -2))
    remaining = wrong.sum((-1, -2))[:, None] - prevented
    correct = pol["pred"] == target
    hits = correct.sum((-1, -2))
    perpair = correct[:, 0].reshape(4, 4, 32, 8).sum(-1)[..., plan["groups"]].sum(-1)
    delta = perpair[:, 1:2] - perpair
    rng = np.random.default_rng(907301)
    draw = rng.integers(16, size=(4096, 16))
    ci = np.moveaxis(
        np.quantile(delta[..., draw].sum(-1), [0.025, 0.975], axis=-1), 0, -1
    )
    wins = (delta.sum(-1) >= 4) & (ci[..., 0] > 0)
    lead = prevented[:, 0:1] - prevented
    useful = lead[2, 3] >= 4 and lead[1, 3] >= -2
    return {
        "hits": hits,
        "ci": ci,
        "prevented": prevented,
        "remaining": remaining,
        "nChecks": (pol["queries"][..., 2] >= 0).sum(-1),
        "nInvalid": (pol["queries"][..., 2] == 0).sum(-1),
        "flips": (pol["pred"] != pol["pred"][:, 4:5]).sum((-1, -2)),
        "useful": np.asarray(useful),
        "strong": np.asarray(useful and lead[2, 1:3].min() >= 2),
        "unique": np.asarray(wins[:3, [0, 2, 3]].all()),
    }


def report():
    return {
        "run": 9073,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9064, 9065, 9072)],
        "seed": 907301,
        "policies": data.METHODS,
        "layout": "One query may affect multiple reports. Conditional paired intervals apply to the learned query order.",
    }, grade(data.read(9072), anchor.read(9065), anchor.labels())


if __name__ == "__main__":
    data.io.save(data.file(9073, "score"), *report())
