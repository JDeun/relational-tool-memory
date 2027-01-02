"""UMBRELLABIRD. Certified bounded reads under changes to a dyadic decoder."""

import json

import torch

SEEDS = range(32501001, 32501009)
# Coefficients in eighths. Last two columns are the reserve and a previously unseen axis.
BASE = (8, 0, 0, 0, 0)
CASES = {
    "old": BASE,
    "in_span": (8, 3, 0, 0, 0),
    "small": (8, 0, 0, 1, 0),
    "large": (8, 0, 0, 4, 0),
    "miss": (8, 0, 0, 0, 4),
}


def design(seed, n=2048):
    g = torch.Generator().manual_seed(seed)

    def signs(*shape):
        return 2 * torch.randint(2, shape, generator=g) - 1

    h = torch.ones((1, 1), dtype=torch.int64)
    for _ in range(4):
        h = torch.kron(torch.tensor([[1, 1], [1, -1]]), h)
    a = signs(16, 1) * h[:, torch.randperm(16, generator=g)[:5]] * signs(1, 5)
    assert torch.equal(a.T @ a, 16 * torch.eye(5, dtype=torch.int64))
    c = torch.randint(-1, 2, (n,), generator=g)
    relation = a[:, 1:3].T[(c < 0).long()]
    b = signs(n, 2)
    x = (
        5 * b[:, :, None] * a[:, 0]
        + 5 * (b.flip(1) * c[:, None])[:, :, None] * relation[:, None, :]
    )
    x += torch.randint(-16, 17, x.shape, generator=g)
    select = signs(n)

    def meter(z):
        return 2 * (torch.randint(4, (n,), generator=g) < (2 + z)).long() - 1

    y = torch.where(select == 1, b[:, 1], b[:, 0]) > 0
    assert torch.equal(x, x.to(torch.int8).long())
    return x, a, meter(c), meter(select), y


def pack(x, cols):
    z = x @ cols  # 1/64 units
    q = (z + 4) // 8
    norm = x.square().sum(2).amax(1)
    radius = norm.double().sqrt().ceil().long()
    assert ((radius**2 >= norm) & (((radius - 1) ** 2 < norm) | (norm == 0))).all()
    over = (q.abs() > 127).flatten(1).any(1) | (radius > 127)
    meta = radius.clamp(max=127) + 128 * over.long()
    return torch.cat((q.flatten(1).clamp(-127, 127) + 128, meta[:, None]), 1).to(
        torch.uint8
    )


def transform(payload, coeff):
    k = (payload.shape[1] - 1) // 2
    z = (payload[:, :-1].long().view(-1, 2, k) - 128) * 8
    h = payload[:, -1].long()
    # Unstored dot product in 1/64 units is at most 4 * ceil(||16x||).
    known = torch.tensor(coeff[:k], dtype=torch.long)
    missing = sum(abs(v) for v in coeff[k:])
    radius = 4 * (known.abs().sum() + missing * (h % 128))
    primary = z @ known
    more = torch.stack((z[:, :, 1], -z[:, :, 2], torch.zeros_like(primary)), 2).flip(1)
    center = primary[:, :, None] + 8 * more
    width = radius[:, None, None] + torch.tensor([32, 32, 0])
    return center, width, h >= 128


def vote(z, j, t):
    w = torch.stack((2 + j, 2 - j, j * 0 + 2), 1)
    s = torch.stack((2 - t, 2 + t), 1)
    return (z.clamp(-1024, 1024) * w[:, None, :] * s[:, :, None]).sum((1, 2))


def raw(x, a, coeff):
    u = x @ (a @ torch.tensor(coeff))
    v = x @ a[:, 1:3]
    return u[:, :, None] + 8 * torch.stack((v[:, :, 0], -v[:, :, 1], u * 0), 2).flip(1)


def fp64(x, a, coeff, j, t):
    xx = x.double() / 16
    u, v, w, e, f = a.T.double() / 4
    if coeff[3] or coeff[4]:
        r = e if coeff[3] else f
        prec = torch.eye(16, dtype=torch.float64) + (coeff[3] + coeff[4]) / 8 * (
            torch.outer(u, r) + torch.outer(r, u)
        )
        u = prec @ u
    else:
        u = u + v * (coeff[1] / 8)
    out = torch.zeros(len(x), dtype=torch.float64)
    for i in range(2):
        for c, axis in [(1, v), (-1, w), (0, v)]:
            val = xx[:, i] @ u + c * (xx[:, 1 - i] @ axis)
            out += (2 + t * (2 * i - 1)) * (2 + c * j) * val.clamp(-2, 2)
    return out


def read(x, a, coeff, payload, j, t):
    z, h, over = transform(payload, coeff)
    low = vote(z - h, j, t)
    high = vote(z + h, j, t)
    retry = over | ((low <= 0) & (high > 0))
    pred = low > 0
    if retry.any():
        pred[retry] = vote(raw(x[retry], a, coeff), j[retry], t[retry]) > 0
    return pred, retry, low, high, vote(z, j, t) > 0, over


def row(x, a, coeff, payload, j, t, y):
    z = raw(x, a, coeff)
    exact = vote(z, j, t)
    assert torch.equal(exact.double(), fp64(x, a, coeff, j, t) * 512)
    pred, retry, low, hi, approx, over = read(x, a, coeff, payload, j, t)
    assert torch.equal(pred, exact > 0)
    assert (over | ((low <= exact) & (exact <= hi))).all()
    m = int(retry.sum())
    return {
        "n": len(y),
        "correct": int((pred == y).sum()),
        "wrong": int((approx != pred).sum()),
        "raw": m,
        "overflow": int(over.sum()),
        "payload": payload.numel(),
        "grid": payload.numel() + 32 * m,
        "fp64": payload.numel() + 256 * m,
    }


def wire(seed):
    x, a, j, t, y = design(seed)
    out = {}
    for k in (3, 4):
        payload = pack(x, a[:, :k])
        base = read(x, a, BASE, payload, j, t)
        items = {}
        for key, coeff in CASES.items():
            orig = read(x, a, coeff, payload, j, t)
            bad = read(x, a, coeff, payload, -j, t)
            for cs, obs, target in (
                (BASE, j, base),
                (coeff, j, orig),
                (coeff, -j, bad),
                (coeff, j, orig),
            ):
                assert all(
                    torch.equal(u, v)
                    for u, v in zip(
                        read(x, a, cs, payload, obs, t), target, strict=True
                    )
                )
            items[key] = {
                "normal": row(x, a, coeff, payload, j, t, y),
                "flipped": row(x, a, coeff, payload, -j, t, y),
                "axis_changes": int((base[0] != orig[0]).sum()),
                "fixes": int((bad[0] != orig[0]).sum()),
            }
        out[str(k)] = items
    return {"seed": seed, "test": out}


def total(rows):
    if isinstance(rows[0], dict):
        return {k: total([r[k] for r in rows]) for k in rows[0]}
    return sum(rows)


def study(seeds=SEEDS):
    wires = [wire(s) for s in seeds]
    test = total([r["test"] for r in wires])
    gates = {}
    for key in ("small", "large"):
        short = test["3"][key]
        ext = test["4"][key]
        gates[key] = all(
            ext[f]["raw"] * 10 < ext[f]["n"] and ext[f]["grid"] < short[f]["grid"]
            for f in ("normal", "flipped")
        )
    return {
        "test": test,
        "wires": wires,
        "checks": gates,
        "passed": all(gates.values()),
        "exact": True,
        "restored": True,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
