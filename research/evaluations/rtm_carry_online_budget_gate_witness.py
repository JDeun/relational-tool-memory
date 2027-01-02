"""R5151. Validate the witnesses on uncompressed row losses, without a solver."""

import json
import sys

import numpy as np
import rtm_carry_online_budget_gate_basis as basis
import torch

REG = "52ad71cc6b7ae374ffb83583f126bb363fba6db0"
LOCK = "b58bb3807df6dcb51674da371e751cb6c127dcf2dbf49ef76434f97824b0aaa2"
LIMIT = 1e-11


def targets(panels, keys):
    fixed = torch.zeros((24, 2), dtype=torch.float64)
    for _, _, _, group, b, c in panels:
        v = b[:, -2:] - c.diagonal(dim1=-2, dim2=-1)[:, -2:]
        fixed.index_add_(0, group[:, 1], v / 4)
    main = torch.tensor([k.endswith("/all") for k in keys])
    return torch.where(main, fixed.amax(1) + 1e-14, -1e-14)


def observations(panels, a, mode, split=False):
    parts = []
    for common, idx, reads, group, b, c in panels:

        def branch(name, x=common, index=idx, raw=reads):
            m = basis.MODES.index(name)
            first, last = [raw[a, :, m, j].transpose(0, 1) for j in index.T]
            return basis.PhaseTrustGate.encode(
                x[:, None].expand(-1, 5, -1), first, last
            )

        if mode == "paired":
            state, direct = branch("direct")
            other, right = branch("internal")
            assert torch.equal(state, other)
            q = torch.cat([direct, right], dim=-1) / 2
        else:
            state, q = branch(mode)
        assert (state == state[:, :1]).all()
        state = state[:, 0]
        if split:
            state = state + 12 * common[:, 4].long()
        parts.append((state, q, group, b[:, 1:], c[:, 1:, 1:]))
    return parts


def point(items, n, k):
    p = torch.zeros((n * k * 5,), dtype=torch.float64)
    assert len({j for j, _ in items}) == len(items)
    for j, v in items:
        assert 0 <= j < len(p) and np.isfinite(v) and v >= 0
        p[j] = v
    p = p.reshape(n, k, 5)
    assert float(p.sum(-1).max()) <= 1 + 1e-12
    return p / torch.clamp_min(p.sum(-1, keepdim=True), 1.0)


def evaluate(parts, x, which=None):
    result = x.new_zeros(24)
    for state, q, group, b, c in parts:
        keep = slice(None) if which is None else group[:, 1] == which
        r, k = group[keep].T
        choice = q[r] @ x[state[r]]
        # Re-evaluate the five seed-specific polynomials on the unmerged rows.
        linear = (choice * b[keep, None]).sum(-1)
        quadratic = (choice * (choice @ c[keep])).sum(-1)
        result.index_add_(0, k, (linear - quadratic).mean(1) / 4)
    return result


def verify(record, parts, target, n=12):
    k = parts[0][1].shape[-1]
    is_solution = record["status"] == "feasible"
    if is_solution:
        x = point(record["point"], n, k)
        gap = evaluate(parts, x) - target
        value = float(gap.min())
        assert value > LIMIT
        return {"rowMargin": value, "error": abs(value - record["lower"])}
    assert record["status"] == "infeasible"
    tangent = torch.zeros((n, k, 5), dtype=torch.float64)
    total = mass = 0.0
    for row in record["proof"]:
        w = row["weight"]
        i = row["row"]
        assert w > 0 and 0 <= i < 24
        x = point(row["point"], n, k).requires_grad_()
        margin = evaluate(parts, x, i)[i] - target[i]
        gradient = torch.autograd.grad(margin, x)[0]
        tangent += w * gradient
        total += w * float(margin.detach() - (gradient * x.detach()).sum())
        mass += w
    assert abs(mass - 1) < 1e-10
    upper = (total + float(tangent.amax(-1).clamp_min(0).sum())) / mass
    corrected = upper + record["correction"]
    assert corrected < -LIMIT
    return {
        "rawUpper": upper,
        "correction": record["correction"],
        "upper": corrected,
        "error": abs(corrected - record["upper"]),
    }


def report():
    path = basis.t.path("5150-gate-capacity.json")
    assert basis.t.sha(path) == LOCK
    src = json.loads(path.read_text())
    meta = basis.load()
    results = {}
    for j, test in enumerate(meta["series"]):
        panels = [basis.read(n, meta) for n in range(4 * j, 4 * j + 4)]
        target = targets(panels, meta["keys"])
        for a, arm in enumerate(basis.ARMS):
            for mode in ("internal", "direct", "untied", "paired"):
                name = f"{arm}/{mode}/R{test}"
                parts = observations(panels, a, mode)
                results[name] = verify(src["results"][name], parts, target)
        print(test, file=sys.stderr, flush=True)
    assert results.keys() == src["results"].keys() and len(results) == 36
    peak = max(x["error"] for x in results.values())
    assert peak < 1e-12
    return {
        "run": 5151,
        "registration": REG,
        "source": LOCK,
        "maxError": peak,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
