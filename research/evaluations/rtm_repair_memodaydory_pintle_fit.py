"""PINTLE. No evaluation outcome enters the fit or threshold choices."""

import rtm_repair_memodaydory_gaff_ops as op
import rtm_repair_memodaydory_pintle_policy as policy
import torch
from rtm_repair_memodaydory_pintle_mix import same


def interaction(features, ids, role, y):
    # A product kernel includes main effects as well as interactions.
    # Separate the two inferred conventions, not the opaque mode IDs.
    gram = torch.ones((len(ids), len(ids)), dtype=features.dtype)
    for j in range(3):
        x = op.unit(features[ids[:, j]])
        gram *= (1 + x @ x.T) / 2
    gram = gram.repeat_interleave(2, 0).repeat_interleave(2, 1)
    gram *= role[:, None] == role[None, :]
    n = len(y)
    a = torch.linalg.solve(gram[:n, :n] + 0.1 * torch.eye(n, dtype=y.dtype), y)
    return gram[n:, :n] @ a, a


def output(z, r, y):
    value, policy_slope, edit = policy.separate(z, r)
    x = torch.stack(
        (
            torch.ones_like(value),
            value,
            policy_slope,
            edit.slope,
            edit.offset,
            value * policy_slope,
            policy.direct(z, r),
        ),
        dim=1,
    )
    x = op.unit(x)
    a = op.ridge(x[: len(y)], y)
    return x[len(y) :] @ a, a


@torch.no_grad()
def fit(cache, train):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    def read(k):
        return torch.from_numpy(cache[k])

    y = torch.tensor(train["observed"], dtype=torch.float64).flatten() * 2 - 1
    info = read("info")
    r = info[:, :, 0].flatten()
    if y.shape != (512,) or r.shape != (1024,):
        raise ValueError("Two training and two held-out modes per command required")
    scores = {}
    record = {}
    for kind in ("internal", "early", "deep"):
        z = op.unit(read(kind).double())
        w = op.ridge(z[:512], y)
        record["head_" + kind] = w
        scores[kind] = z[512:] @ w

    def predict(k):
        return op.unit(read(k).double()) @ record["head_internal"]

    for kind in ("reversed", "ignore", "body"):
        scores[kind] = predict(kind)
    for name, v in zip(("emb", "l0", "l2", "l4"), read("scores"), strict=True):
        scores[name] = policy.direct(v[256:], r[512:])
        scores[name + "Bit"] = policy.direct(v[256:], r[512:], True)
    chosen = read("chosen")
    scores["select"] = policy.direct(chosen[256:], r[512:])
    scores["output"], record["head_output"] = output(chosen, r, y)
    scores["kernel"], record["head_kernel"] = interaction(
        read("features")[1].double(), cache["lookup"], r, y
    )
    mask = read("edited")
    old = scores["internal"]
    new, undo, again = [predict(k) for k in ("editNew", "editUndo", "editAgain")]
    record.update(editNew=new, editUndo=undo, editAgain=again)
    checks = {
        "otherRead": same(old[~mask], new[~mask]),
        "scoresMove": not same(old[mask], new[mask]),
        "decisionsMove": bool(((old[mask] > 0) != (new[mask] > 0)).any()),
        "restoredRead": same(old, undo),
        "reappliedRead": same(new, again),
    }
    sign = info[256:, :, 1]
    ask = info[256:, :, 2].tolist()
    pred = {}
    for k, value in scores.items():
        record["score_" + k] = value
        pred[k] = {
            "bits": ((value > 0).long().reshape(256, 2) ^ sign).tolist(),
            "ask": ask,
        }
    return pred, {k: v.numpy() for k, v in record.items()}, checks
