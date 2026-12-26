"""TANDEM. Matched heads for forced-source pairs and calibration."""

import torch
from rtm_repair_memodaydory_gaff_ops import unit
from rtm_repair_memodaydory_tandem_mix import balanced, same, terms
from rtm_repair_memodaydory_tandem_policy import policies


def direct(z, role):
    a, b = terms(z).clamp(-1, 1).unbind(1)
    return a[:, None] + (1 - 2 * role) * b[:, None]


def compose(z, role, hard):
    parts = z[:, 3:].clamp(-1, 1)
    if hard:
        parts = 2 * (parts > 0).to(z) - 1
    a, b = parts[:, 2:].unbind(-1)
    return ((a + b)[:, None] + (b - a)[:, None] * parts[:, :2].gather(1, role)) / 2


def design(x):
    return unit(x.double().flatten(2))


def ridge(x, y):
    """Reweight pairs by the need for a switch, not by the requested role."""
    w = balanced(y[:, 0] != y[:, 1]).repeat_interleave(2)
    z = design(x).flatten(0, 1)
    return z.T @ torch.linalg.solve(z @ z.T + torch.diag(0.1 / w), y.flatten())


@torch.no_grad()
def fit(cache, train, histories):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    def read(k):
        return torch.from_numpy(cache[k])

    info = read("info")
    r = info[:, :, 0]
    sign = info[:, :, 1]
    y = 2 * torch.tensor(train["observed"], dtype=torch.float64) - 1
    n = len(y)
    if not torch.equal(y, 2 * torch.tensor(train["forced"]).gather(1, r[:n]) - 1):
        raise ValueError("Training role mismatch")
    values = read("scores")
    base = direct(values[1], r)
    query = base * (1 - 2 * sign)
    # Match sign-XOR tie handling when the unsigned margin is exactly zero.
    query = torch.where((base == 0) & (sign == 1), torch.finfo(query.dtype).tiny, query)
    tables = policies(train, *histories, query[:n].numpy(), query[n:].numpy())
    scores = {}
    arrays = {}
    for name, z in zip(("emb", "l0", "l2", "l4"), values, strict=True):
        scores[name] = direct(z[n:], r[n:])
        scores[name + "Bit"] = compose(z[n:], r[n:], True)
    scores["product"] = compose(values[1, n:], r[n:], False)
    scores["unweighted"] = direct(read("unweighted")[n:], r[n:])
    for name in ("internal", "output"):
        x = read(name)
        coef = ridge(x[:n], y)
        arrays["coef_" + name] = coef
        scores[name] = design(x[n:]) @ coef

    def predict(h):
        return design(h) @ arrays["coef_internal"]

    scores["removed"] = predict(read("removed")[:, None].expand(-1, 2, -1, -1))
    scores["opposite"] = predict(read("opposite"))
    scores["fold"] = predict(read("fold")[n:])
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
    for name, s in scores.items():
        arrays["score_" + name] = s
        pred[name] = {
            "bits": ((s > 0).long() ^ sign[n:]).tolist(),
            "policy": tables["joint"].tolist(),
        }
    for name in ("independent", "robust", "driftOnly"):
        pred[name] = {"bits": pred["internal"]["bits"], "policy": tables[name].tolist()}
    return pred, {k: v.numpy() for k, v in arrays.items()}, checks
