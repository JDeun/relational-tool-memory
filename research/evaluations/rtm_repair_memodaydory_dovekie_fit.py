"""DOVEKIE. Whole-tool exclusion and policy calibration per route.

The only references are training rows. Batched evaluation never exchanges
features, observations or decisions between modes or translations.
"""

import torch
from rtm_repair_memodaydory_dovekie_policy import policies
from rtm_repair_memodaydory_gaff_ops import unit


def matrices(x, ref, contract=False):
    """Cosines via normalized features or raw row dots and separate norms."""
    if x.ndim != 4 or x.shape[1:3] != (2, 2) or ref.shape[1:] != x.shape[1:]:
        raise ValueError("two slots per mode")
    for i in (0, 1):
        a = x[:, :, i].flatten(0, 1).double()
        b = ref[:, :, i].flatten(0, 1).double()
        if contract:
            na = a.norm(dim=1).clamp_min(1e-12)
            nb = b.norm(dim=1).clamp_min(1e-12)
            yield ((a @ b.T) / na[:, None]) / nb
        else:
            yield unit(a) @ unit(b).T


def kernel(x, ref, mode="internal"):
    a, b = matrices(x, ref, mode == "fold")
    if mode == "linear":
        return (a + b) / 2
    return (a + b + a * b) / 3


def cross(train_gram, y, tools, balance, uniform=False, alt=None):
    """Exclude a complete tool from coefficient and weight estimation.
    alt supplies query rows only for controls with the same fitted head.
    """
    n = len(tools)
    if (
        train_gram.shape != (2 * n, 2 * n)
        or y.shape[:2] != (n, 2)
        or balance.shape != (n,)
        or len(tools.unique()) < 2
    ):
        raise ValueError("invalid tool blocks")
    targets = y.double().reshape(2 * n, -1)

    def solve(keep):
        mask = keep.repeat_interleave(2)
        group = balance[keep]
        w = torch.ones(len(group), dtype=torch.float64)
        if not uniform:
            k = int(group.sum())
            if not 0 < k < len(group):
                raise ValueError("missing stratum")
            w[group] = len(group) / (2 * k)
            w[~group] = len(group) / (2 * (len(group) - k))
        gram = train_gram[mask][:, mask]
        result = torch.linalg.solve(
            gram + torch.diag(0.1 / w.repeat_interleave(2)), targets[mask]
        )
        return mask, result

    out = torch.empty_like(targets)
    query = train_gram if alt is None else alt
    for t in tools.unique():
        mask, coef = solve(tools != t)
        out[~mask] = query[~mask][:, mask] @ coef
    _, coef = solve(torch.ones(n, dtype=torch.bool))
    return out, coef


def compose(scores, hard):
    z = scores.clamp(-1, 1)
    if hard:
        z = 2 * (z > 0).double() - 1
    choose, off, on = z.unbind(-1)
    return ((1 - choose) * off + (1 + choose) * on) / 2


def polar(z, sign):
    value = z * (1 - 2 * sign)
    return torch.where((z == 0) & (sign == 1), torch.finfo(z.dtype).tiny, value)


def same(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and a.numpy().tobytes() == b.numpy().tobytes()
    )


@torch.no_grad()
def fit(cache, train, histories):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    def read(key):
        return torch.from_numpy(cache[key])

    n = len(histories[0]["tools"])
    tools = torch.tensor(histories[0]["tools"])
    role, sign = read("info")[:, :, 0].long(), read("info")[:, :, 1].long()
    y = 2 * torch.tensor(train["observed"], dtype=torch.float64) - 1
    forced = torch.tensor(train["forced"])
    balance = forced[:, 0] != forced[:, 1]
    if not torch.equal(y, 2 * forced.gather(1, role[:n]) - 1):
        raise ValueError("interventions disagree")
    parts = 2 * torch.tensor(train["parts"], dtype=torch.float64) - 1
    op = torch.cat(
        (
            parts[:, :2].gather(1, role[:n])[:, :, None],
            parts[:, None, 2:].expand(-1, 2, -1),
        ),
        dim=-1,
    )
    pred, arrays, scores = {}, {}, {}

    def install(key, z):
        if z.shape != (2 * n, 2) or not torch.isfinite(z).all():
            raise ArithmeticError("invalid margins")
        scores[key] = z
        signed = polar(z, sign)
        tables = policies(train, *histories, signed[:n].numpy(), signed[n:].numpy())
        bits = (signed[n:] > 0).long().tolist()
        pred[key] = {"bits": bits, "policy": tables["safe"].tolist()}
        if key == "internal":
            for name in ("independent", "robust", "driftOnly", "joint"):
                pred[name] = {"bits": bits, "policy": tables[name].tolist()}
        arrays["score_" + key] = z.numpy()

    for key in (
        "internal",
        "emb",
        "l0",
        "l2",
        "l4",
        "mlp",
        "late",
        "plain",
        "linear",
        "uniform",
    ):
        feature = "internal" if key in ("linear", "uniform") else key
        x = read(feature)
        gram = kernel(x, x[:n], key)
        out, coef = cross(gram[: 2 * n], y, tools, balance, key == "uniform")
        install(key, torch.cat((out, gram[2 * n :] @ coef)).reshape(-1, 2))
        arrays["coef_" + key] = coef.numpy()
        if key == "l0":
            parts_train, alpha = cross(gram[: 2 * n], op, tools, balance)
            full = torch.cat((parts_train, gram[2 * n :] @ alpha))
            arrays["coef_parts"] = alpha.numpy()
            for name, hard in (("l0Soft", False), ("l0Bit", True)):
                install(name, compose(full, hard).reshape(-1, 2))
    # Query-only ablations and an arithmetic identity. Fit the same head.
    original = read("internal")
    ref = original[:n]
    train_gram = kernel(original, ref)[: 2 * n]
    for key in ("removed", "opposite", "fold"):
        x = original if key == "fold" else read(key)
        query = kernel(x, ref, key)
        out, coef = cross(train_gram, y, tools, balance, alt=query[: 2 * n])
        if not same(coef, torch.from_numpy(arrays["coef_internal"])):
            raise ArithmeticError("changed fitted head")
        install(key, torch.cat((out, query[2 * n :] @ coef)).reshape(-1, 2))

    def predict(key):
        gram = kernel(torch.cat((ref, read(key))), ref)
        return (gram[2 * n :] @ torch.from_numpy(arrays["coef_internal"])).reshape(
            -1, 2
        )

    old = scores["internal"][n:]
    mask = read("edited").bool()
    new, undo, again = [predict(k) for k in ("editNew", "editUndo", "editAgain")]
    checks = {
        "otherRead": same(old[~mask], new[~mask]),
        "scoresMove": not same(old[mask], new[mask]),
        "decisionsMove": bool(((old[mask] > 0) != (new[mask] > 0)).any()),
        "restoredRead": same(old, undo),
        "reappliedRead": same(new, again),
        "foldDecisionsEqual": pred["internal"]["bits"] == pred["fold"]["bits"],
        "foldPolicyEqual": pred["internal"]["policy"] == pred["fold"]["policy"],
        "foldAgreement": torch.allclose(
            scores["internal"], scores["fold"], rtol=0, atol=1e-8
        ),
    }
    arrays.update(editNew=new.numpy(), editUndo=undo.numpy(), editAgain=again.numpy())
    return pred, arrays, checks
