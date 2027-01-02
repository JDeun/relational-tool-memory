"""GUDGEON heads on identical decoded edits and precommitted signal policies."""

import torch
from rtm_repair_memodaydory_gaff_ops import operator, ridge, unit
from rtm_repair_memodaydory_gudgeon_mix import same, select


def direct(z, r, hard=False):
    act = operator(z[:, 2:], hard)
    v = z[:, :2].gather(1, r)
    if hard:
        v = 2 * (v > 0).to(v) - 1
    return act.slope[:, None] * v + act.offset[:, None]


def joined(z, r, interaction=False):
    a = select(z[:, :2], r)
    m = z[:, 2:3].expand_as(a)
    if not interaction:
        return torch.cat((a, m), -1)
    b = select(z[:, :2], 1 - r)
    return torch.cat((a, b, a * b, m), -1)


def output(z, r):
    a = z[:, :2].gather(1, r)
    b = z[:, :2].gather(1, 1 - r)
    c = operator(z[:, 2:])
    return torch.stack(
        (
            torch.ones_like(a),
            a,
            b,
            a * b,
            c.slope[:, None].expand_as(a),
            c.offset[:, None].expand_as(a),
            direct(z, r),
        ),
        dim=-1,
    )


@torch.no_grad()
def fit(cache, train):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    def read(k):
        return torch.from_numpy(cache[k])

    info = read("info")
    r = info[:, :, 0]
    labels = torch.tensor(train["parts"], dtype=torch.float64)
    target = labels[:, :2].gather(1, r[:256]) * 2 - 1
    final = torch.tensor(train["observed"], dtype=torch.float64) * 2 - 1
    y = target.flatten()
    values = read("scores").double()
    z = values[1]
    c = operator(z[256:, 2:])
    arrays = {}
    scores = {}
    for key, part in zip(("emb", "l0", "l2", "l4"), values, strict=True):
        scores[key] = direct(part[256:], r[256:])
        scores[key + "Bit"] = direct(part[256:], r[256:], True)

    def apply(s):
        return c.slope[:, None] * s.clamp(-1, 1) + c.offset[:, None]

    def learn(name, features, goal):
        x = unit(features.double().reshape(1024, -1))
        head = ridge(x[:512], goal)
        arrays["coef_" + name] = head
        return (x[512:] @ head).reshape(256, 2)

    states = read("branches")
    scores["internal"] = apply(learn("internal", select(states, r), y))
    scores["chosen"] = apply(learn("chosen", joined(read("chosen"), r), y))
    scores["product"] = apply(learn("product", joined(read("chosen"), r, True), y))
    scores["post"] = apply(learn("post", joined(read("post"), r), y))
    scores["closed"] = apply(learn("closed", select(read("closed"), r), y))
    scores["output"] = learn("output", output(z, r), final.flatten())

    def predict(h):
        value = unit(h.double().reshape(512, -1)) @ arrays["coef_internal"]
        return apply(value.reshape(256, 2))

    rv = r[256:]
    scores["removed"] = predict(select(states[256:], torch.zeros_like(rv)))
    scores["opposite"] = predict(select(states[256:], 1 - rv))
    scores["fold"] = predict(select(read("folded")[256:], rv))
    old = scores["internal"]
    mask = read("edited")
    new, undo, again = [predict(read(k)) for k in ("editNew", "editUndo", "editAgain")]
    checks = {
        "otherRead": same(old[~mask], new[~mask]),
        "scoresMove": not same(old[mask], new[mask]),
        "decisionsMove": bool(((old[mask] > 0) != (new[mask] > 0)).any()),
        "restoredRead": same(old, undo),
        "reappliedRead": same(new, again),
        "foldDecisionsEqual": torch.equal(old > 0, scores["fold"] > 0),
    }
    arrays.update(editNew=new, editUndo=undo, editAgain=again)
    pred = {}
    sign = info[256:, :, 1]
    policy = info[256:, :, 2:].tolist()
    for name, s in scores.items():
        arrays["score_" + name] = s
        pred[name] = {"bits": ((s > 0).long() ^ sign).tolist(), "policy": policy}
    return pred, {k: v.numpy() for k, v in arrays.items()}, checks
