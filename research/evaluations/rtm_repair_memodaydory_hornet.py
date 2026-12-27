"""HORNET. One read combines a learned report likelihood and four switch rates."""

import json
import math
from typing import NamedTuple

import rtm_repair_memodaydory_dragonfly as a
import rtm_repair_memodaydory_titanium as t
import torch

DT = a.DT
SEEDS = range(1898101, 1898105)
R = 25 / 32
C = 9 / 16
N = 256
T = 48


class Input(NamedTuple):
    report: torch.Tensor
    probe: torch.Tensor
    verified: torch.Tensor


class Trial(NamedTuple):
    inputs: Input
    truth: torch.Tensor
    rate: torch.Tensor


def sign(rng, p):
    return 2 * (torch.rand(p.shape, dtype=DT, generator=rng) < p).long() - 1


def observe(rng, theta, rel=R):
    p = torch.full(theta.shape, 0.5, dtype=DT)
    y = sign(rng, p)
    strong = y * sign(rng, p + rel / 2)
    weak = sign(rng, p)
    left = torch.where(theta > 0, strong, weak)
    right = torch.where(theta > 0, weak, strong)
    code = 2 * (left > 0).long() + (right > 0).long()
    return code, y.to(DT)


def calibration(seed, n=4096, rel=R, bias=C):
    rng = torch.Generator().manual_seed(seed)
    group = 2 * (torch.arange(n) % 2) - 1
    theta = sign(rng, (1 + bias * group.to(DT)) / 2)
    report, y = observe(rng, theta, rel)
    means = []
    for value in (-1, 1):
        estimates = []
        for j in range(4):
            ids = (group == value) & (report == j)
            estimates.append(y[ids].sum() / (ids.sum() + 2))
        means.append(torch.stack(estimates))
    minus, plus = means
    return torch.stack([(plus + minus) / 2, (plus - minus) / 2], 1)


def oracle(rel=R, bias=C):
    return torch.tensor(
        [[-rel, 0.0], [0.0, -rel * bias], [0.0, rel * bias], [rel, 0.0]], dtype=DT
    )


def sample(seed, n=N, length=T, rel=R, bias=C):
    rng = torch.Generator().manual_seed(seed)
    rates = a.H[torch.arange(n) % 4]
    initial = sign(rng, torch.full((n, 1), 0.5, dtype=DT))
    changes = sign(rng, 1 - rates[:, None].expand(n, length))
    group = initial * changes.cumprod(1)
    theta = sign(rng, (1 + bias * group.to(DT)) / 2)
    report, truth = observe(rng, theta, rel)
    # The device has the same wiring, but the independent forced run has
    # fresh truth and noise. There is no later use for a last-device probe.
    probe, verified = observe(rng, theta[:, :-1], rel)
    return Trial(Input(report, probe, verified), truth, rates)


def mapping(stack, estimated):
    x = stack.ctx.net.w["model.embed_tokens.weight"][8:12]
    w = torch.linalg.pinv(x) @ estimated
    y = x @ w
    if float((y - estimated).abs().max()) > 1e-10:
        raise ArithmeticError("bad training code")
    return y


def evidence(x, table):
    z = table[x.probe]
    b = x.verified * z[..., 1] / (1 + x.verified * z[..., 0])
    if not bool((b.abs() < 1).all()):
        raise ValueError("invalid learned emission")
    return b


def raw_read(z, b):
    if z.shape[:2] != (len(b), b.size(1) + 1):
        raise ValueError("only past observations")
    k, v, d, beta = a.parameters(b)
    q = a.A * torch.cat((z, torch.zeros_like(z[:, :, :1])), 2)
    query = q[:, :, None, :].expand(-1, -1, 2, -1)
    return a.d.recurrent(query, k, v, d, beta)


def direct(z, b):
    ref = a.reference(b)
    return (ref * z[:, :, None, :]).sum((2, 3))


def scores(stack, x, estimated, exact):
    table = mapping(stack, estimated)
    z = table[x.report]
    b = evidence(x, table)
    raw = raw_read(z, b)
    neural = raw[:, :, :, 0].sum(-1)
    # Post-normalization diagnostic with unit gates and unit output weights,
    # before any learned output projection. No standard layer output claimed.
    groups = raw.reshape(len(z), z.size(1), 2, 4)
    norm = stack.nets[1].norm(groups)
    normalized = norm[:, :, :, ::2].sum((-1, -2))
    last = torch.cat((torch.zeros_like(z[:, :1, 0]), b * (1 - 2 * a.H).mean()), 1)
    return {
        "write": neural,
        "group_norm": normalized,
        "direct": direct(z, b),
        "removed": z[:, :, 0],
        "reverse": direct(z, -b),
        "recent": z[:, :, 0] + z[:, :, 1] * last,
        "oracle": direct(exact[x.report], evidence(x, exact)),
    }


def grade(out, data):
    if not all(torch.isfinite(y).all() for y in out.values()):
        raise ArithmeticError("invalid score")
    correct = {k: (x >= 0) == (data.truth > 0) for k, x in out.items()}
    agree = (data.inputs.report == 0) | (data.inputs.report == 3)
    best = correct["write"]
    result = {}
    for k, y in correct.items():
        gap = best.long() - y.long()
        result[k] = {
            "hits": int(y.sum()),
            "agreement": int((y & agree).sum()),
            "conflict": int((y & ~agree).sum()),
            "fixed": int((gap > 0).sum()),
            "lost": int((gap < 0).sum()),
            "last": int(y[:, -1].sum()),
            "joint": int(y.all(1).sum()),
            "max_row": int(gap.sum(1).max()),
            "rates": [int(y[data.rate == h].sum()) for h in a.H],
        }
    return {"metrics": result, "n": best.numel(), "agree": int(agree.sum())}


def run(seed):
    stack = t.make(seed)
    fitted = calibration(seed + 30)
    data = sample(seed + 60)
    predictions = scores(stack, data.inputs, fitted, oracle())
    return {
        "seed": seed,
        "fit": fitted.tolist(),
        "max_coefficient_error": float((fitted - oracle()).abs().max()),
        **grade(predictions, data),
    }


def summary(rows):
    result = {}
    for k in rows[0]["metrics"]:
        parts = [z["metrics"][k] for z in rows]
        gaps = [z["fixed"] - z["lost"] for z in parts]
        result[k] = {
            key: sum(v[key] for v in parts)
            for key in parts[0]
            if key not in ("rates", "max_row")
        }
        result[k].update(
            min_leave_stream=sum(gaps) - max(v["max_row"] for v in parts),
            min_leave_model=sum(gaps) - max(gaps),
            rates=[sum(v) for v in zip(*(z["rates"] for z in parts), strict=True)],
        )
    return {
        "metrics": result,
        "n": sum(r["n"] for r in rows),
        "agree": sum(r["agree"] for r in rows),
    }


def norm_factor(z):
    return a.A / (math.sqrt(3) * (a.A * a.A * z.square().sum(-1) + a.EPS).sqrt())


if __name__ == "__main__":
    a.setup()
    rows = [run(seed) for seed in SEEDS]
    print(
        json.dumps(
            {"rows": rows, "summary": summary(rows)}, sort_keys=True, allow_nan=False
        )
    )
