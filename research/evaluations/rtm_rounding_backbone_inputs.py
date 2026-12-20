"""R5774. Encode new histories using the frozen R5772 weights. No test rates."""

import numpy as np
import rtm_rounding_reliability_score as score
import torch
from rtm_carry_online_budget_confirmation_source_frontier import store_results

exp = score.exp
data = exp.data
REG = "4212ec482ae36fe2fee08fcb0270d8e29fa0f539"
DEST = exp.DEST.with_name("rtm-autoresearch-5774-rounding-inputs.json")
KEYS = ("run", "registration", "previous", "seeds", "sizes")
SIZES = (8192, 2048, 2048, 2048)


def histories():
    rng = np.random.default_rng(577401)
    codes = data.signatures()
    dev = data.observe(rng, data.development(rng, SIZES[0]), codes)
    rng = np.random.default_rng(577402)
    x = data.observe(rng, data.schedule(rng, data.N)[:, :32], codes)
    bad, restored = data.revision(x)
    return (dev[:, :32].copy(), x, bad, restored), dev[:, 32, -1].astype(float)


@torch.no_grad()
def encode(x, weights):
    models = [exp.reload(w) for w in weights]
    parts = []
    for batch in torch.from_numpy(x).float().split(512):
        relation, h, r = models[0](batch, True)
        plain = models[1](batch, False)[0]
        off = models[0](batch, False)[0]
        parts.append(
            (torch.cat([h, r], dim=1), torch.stack([relation, plain, off], dim=1))
        )
    return tuple(
        torch.cat(values).double().numpy() for values in zip(*parts, strict=True)
    )


def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    v = data.base.pred.locked(exp.DEST, score.SHA)
    parts, y = histories()
    assert tuple(map(len, parts)) == SIZES
    initial = exp.unique_rows(v["x"]) | exp.unique_rows(v["trainX"])
    new = exp.unique_rows(np.concatenate(parts[:2]))
    assert len(new) == sum(SIZES[:2]) and not (initial & new)
    rows = np.concatenate(parts)
    states, logits = map(
        np.stack, zip(*(encode(rows, w) for w in v["weights"]), strict=True)
    )
    direct = data.direct(rows)
    for block in (states, logits, direct):
        np.testing.assert_array_equal(block[:, 8192:10240], block[:, -2048:])
    costs = data.policy_cost()
    np.testing.assert_array_equal(costs, v["policyCosts"])
    return (
        {
            "run": 5774,
            "registration": REG,
            "previous": score.SHA,
            "seeds": exp.SEEDS,
            "sizes": SIZES,
            "initial": len(initial),
            "unique": len(new),
            "overlap": 0,
            "axes": "train,normal,damaged,restored; states=seed,row,[h8,r8]; logits=seed,row,[relation,plain,off]; direct=estimator,row; y=development only",
        },
        {
            "states": states,
            "logits": logits,
            "direct": direct,
            "y": y,
            "x": rows,
            "costs": costs,
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
