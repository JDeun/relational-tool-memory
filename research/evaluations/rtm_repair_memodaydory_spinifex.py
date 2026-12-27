"""SPINIFEX. Cache six projected coordinates and certify the sign after report edits."""

import json

import torch
from rtm_repair_memodaydory_weaverbird import f, h, m, q, trust, w

SEEDS = range(31301001, 31301009)
STEPS = {8: 0.25, 6: 1.0, 4: 4.0}
CASES = ("usual", "absent", "half", "ignored")


def project(d, model):
    return d.x @ (torch.linalg.inv(model.cov) @ model.vec.T)


def pack(z, bits):
    mid = 1 << (bits - 1)
    scaled = (z.flatten(1) / STEPS[bits]).round().long() + mid
    clipped = scaled.clamp(0, 2 * mid - 1)
    bad = (scaled != clipped).any(1)
    code = (clipped << (bits * torch.arange(6))).sum(1) + (bad.long() << (bits * 6))
    size = (6 * bits + 8) // 8
    return ((code[:, None] >> (8 * torch.arange(size))) & 255).to(torch.uint8)


def unpack(payload, bits):
    shifts = torch.arange(payload.shape[1]) * 8
    code = (payload.long() << shifts).sum(1)
    v = (code[:, None] >> (bits * torch.arange(6))) & ((1 << bits) - 1)
    return ((v.double() - (1 << (bits - 1))) * STEPS[bits]).view(-1, 2, 3), (
        code >> (6 * bits)
    ).bool()


def minimum(a, b, width):
    # Minimum of a exp(t) + b exp(-t) for -width <= t <= width.
    lo, hi = (-width).exp(), width.exp()
    result = torch.minimum(a * lo + b * hi, a * hi + b * lo)
    interior = (a > 0) & (b > 0) & (a * lo.square() <= b) & (b <= a * hi.square())
    return torch.where(interior, 2 * (a * b).clamp_min(0.0).sqrt(), result)


def interval(contrib, width, dominant, other):
    def lower(signed, direction):
        weights = signed * (-direction[:, None, :] * width[..., None]).exp()
        a = (weights * (other > 0)[:, None, :]).sum(-1)
        b = (weights * (other < 0)[:, None, :]).sum(-1)
        return minimum(a, b, width).sum(1)

    return lower(contrib, dominant), -lower(-contrib, -dominant)


def bounds(z, bits, d, model):
    prec = torch.linalg.inv(model.cov)
    u, v, y = model.vec
    side = torch.stack((v, -y, y * 0))
    extra = torch.cat((z[:, :, 1:].flip(1), torch.zeros_like(z[:, :, :1])), 2)
    state = z[:, :, 0][:, None] + d.o[:, None, None] * h.C[:, None] * extra.transpose(
        1, 2
    )
    offset = ((side @ prec) * side).sum(1)
    cross = 2 * d.o[:, None] * (side @ prec @ u)
    weights, r = h.inputs(d, model.law)
    joint = (
        state @ q.SIGNS.T
        + (weights.log() - offset)[..., None]
        - cross[..., None] * q.SIGNS.prod(1)
    )
    mass = joint.flatten(1).softmax(-1).view_as(joint)
    votes = (q.SIGNS[:, 0] * (1 - r[:, None]) + q.SIGNS[:, 1] * (1 + r[:, None])) / 2
    signed = mass * votes[:, None, :]
    center = signed.sum((1, 2))
    width = STEPS[bits] / 2 * (1 + h.C.abs())[None]
    uncertainty = 2 * width[..., None] * signed.sign()
    lo = (signed * (-uncertainty).exp()).sum((1, 2))
    hi = (signed * uncertainty.exp()).sum((1, 2))
    dominant = torch.where((r > 0)[:, None], q.SIGNS[:, 1], q.SIGNS[:, 0])
    other = dominant * q.SIGNS.prod(1)
    tight, upper = interval(signed, width, dominant, other)
    assert torch.all(tight >= lo - 1e-10) and torch.all(upper <= hi + 1e-10)
    assert torch.all(tight <= center + 1e-10) and torch.all(upper >= center - 1e-10)

    def unsure(left, right):
        return (left <= 1e-10) & (right >= -1e-10)

    return center > 0, unsure(lo, hi), unsure(tight, upper)


def edit(d, field):
    x = getattr(d, field).clone()
    x[::2, 0] *= -1
    return d._replace(**{field: x})


def compute(payload, bits, d, model):
    z, over = unpack(payload, bits)
    pred, loose, tight = bounds(z, bits, d, model)
    out = pred.clone()
    idx = torch.where(over | tight)[0]
    if len(idx):
        data = m.Input(*(x[idx] for x in d))
        wgt, r = h.inputs(data, model.law)
        out[idx] = h.raw(data, wgt, r, model.vec, torch.linalg.inv(model.cov)) > 0.5
    return out, pred, loose | over, tight | over, over


def check(payload, bits, d, model, field):
    bad = edit(d, field)
    orig = compute(payload, bits, bad, model)
    good = compute(payload, bits, d, model)
    pairs = [(bad, orig), (d, good)]
    out = {}
    for name, (data, calc) in zip(("corrupt", "clean"), pairs, strict=True):
        ref = f.read(data, model)[-1]
        corrected, approx, loose, tight, over = calc
        assert torch.equal(ref, corrected)
        assert not (tight & ~loose).any()
        assert not ((ref != approx) & ~tight).any()
        out[name] = {
            "n": len(ref),
            "wrong": int((ref != approx).sum()),
            "simple": int(loose.sum()),
            "tight": int(tight.sum()),
            "overflow": int(over.sum()),
        }
    current = bad
    for res in (good, orig, good):
        current = edit(current, field)
        assert all(
            torch.equal(x, y)
            for x, y in zip(res, compute(payload, bits, current, model), strict=True)
        )
    out["changed"] = int((orig[0] != good[0]).sum())
    return out


def episode(seed, name):
    kind, success = f.CASES[name]
    config = w.design(seed, kind)
    x, y = h.anchors(seed + 100, 8, config.world, config.a)
    anchor = (x * y[..., None]).mean((0, 1))
    plain = w.calibration(seed + 1000, config, 7168)
    start = f.base_fit(plain, anchor)
    forced = f.force(seed + 2000, config, 1024, 1, success)
    model, _ = trust(start, plain, forced)
    support = w.target(seed + 3000, config, kind)[0]
    model = f.adapt(support, model)
    d = w.target(seed + 4000, config, kind)[0]
    raw = project(d, model)
    result = {}
    for bits, step in STEPS.items():
        encoded = pack(raw, bits)
        z, over = unpack(encoded, bits)
        assert torch.all((z[~over] - raw[~over]).abs() <= step * 0.5 + 1e-12)
        result[str(bits)] = {
            "bytes": encoded.numel(),
            "unpacked": raw.numel() * raw.element_size(),
            **{field: check(encoded, bits, d, model, field) for field in ("n", "t")},
        }
    return result


def wiring(seed):
    return {
        "seed": seed,
        "rows": {k: episode(seed + 10000 * j, k) for j, k in enumerate(CASES)},
    }


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = m.b.total([r["rows"] for r in wires])
    gates = {}
    for bits in map(str, STEPS):
        checks = [
            v[bits][field][key]
            for v in test.values()
            for field in ("n", "t")
            for key in ("corrupt", "clean")
        ]
        gates[bits] = {
            "fewer": all(z["tight"] < z["simple"] for z in checks),
            "below_tenth": all(z["tight"] < z["n"] * 0.1 for z in checks),
            "range": [min(z["tight"] for z in checks), max(z["tight"] for z in checks)],
        }
    return {
        "wires": wires,
        "test": test,
        "gates": gates,
        "preserved": True,
        "passed": gates["8"]["fewer"] and gates["8"]["below_tenth"],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
