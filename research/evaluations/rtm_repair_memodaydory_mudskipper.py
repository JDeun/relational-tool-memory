"""MUDSKIPPER. Learn a shared conditioning basis without labels."""

import json

import rtm_repair_memodaydory_sawfish as s
import torch

t, f = s.t, s.f
SIGMA = 1 / 256
METHODS = ("recurrent", "direct", "ordered")


def schedule(base, count=16):
    names = ("hidden", "cal", "x", "noise", "w", "q")
    rows = [
        dict(zip(names, range(i, i + len(names)), strict=True))
        for i in range(base, base + count * 10, 10)
    ]
    seeds = [k for r in rows for k in r.values()]
    if len(seeds) != len(set(seeds)) or not all(base <= k < base + 1000 for k in seeds):
        raise ValueError("seed overlap")
    return rows


def draw(rows, n=128, steps=18, count=64):
    def normal(name, *shape):
        return torch.stack([f.rand(f.rng(r[name]), *shape) for r in rows])

    def inputs(name, *shape):
        x = normal(name, *shape, 3)
        x[..., 1] = x[..., 0] + SIGMA * x[..., 1]
        return x

    # The generating rotation is private to the simulator.
    u, r = torch.linalg.qr(normal("hidden", 3, 3))
    hidden = u * torch.sign(r.diagonal(dim1=-2, dim2=-1))[:, None, :]
    if not torch.allclose(
        hidden.mT @ hidden, torch.eye(3, dtype=f.D), atol=1e-12, rtol=0
    ):
        raise ArithmeticError("rotation")
    cal = inputs("cal", count) @ hidden
    w = normal("w", n, 3)
    x = inputs("x", n, steps)
    y = f.dot(x, w[:, :, None]) + SIGMA * normal("noise", n, steps)
    q = normal("q", n, 3)
    q = torch.stack((f.AXIS.expand_as(q), q / q.norm(dim=-1, keepdim=True)), 2)
    target = f.dot(q, w[:, :, None])
    x, q = x @ hidden[:, None], q @ hidden[:, None]
    return cal, t.Data(*(z.flatten(0, 1) for z in (x, y, q, target)), SIGMA)


def pca(cal):
    """Centered calibration covariance. Only rotate observations at inference."""
    centered = cal.double() - cal.double().mean(1, keepdim=True)
    _, basis = torch.linalg.eigh(centered.mT @ centered / (cal.size(1) - 1))
    pivot = basis.abs().argmax(1, keepdim=True)
    basis = basis * basis.gather(1, pivot).sign()
    return basis.float()


def rotate(x, basis):
    return (x.reshape(len(basis), -1, 3) @ basis).reshape_as(x)


def direct(state, x, y, sigma, ordered=False):
    lt, mean = state[:, :, :3], state[:, :, 3]
    z = f.mv(lt, x)
    px = f.mv(lt.mT, z)
    denom = sigma**2 + f.dot(z, z)
    out = mean + px * ((y - f.dot(x, mean)) / denom)[:, None]
    if ordered:
        radius = z.norm(dim=-1)
        d = (sigma**2 + radius.square()).sqrt()
        beta = radius.square() / (d * (d + sigma))
        k = z / torch.where(radius > 0, radius, 1)[:, None]
        residual = -(lt * k[:, :, None]).sum(1)
        new = lt + k[:, :, None] * (beta[:, None] * residual)[:, None, :]
    else:
        d = denom.sqrt()
        projection = f.mv(lt.mT, z) / (d * (d + sigma))[:, None]
        new = lt - z[:, :, None] * projection[:, None, :]
    return torch.cat((new, out[:, :, None]), 2)


def trace(x, y, sigma, method):
    if method not in METHODS:
        raise ValueError("method")
    state = f.init(len(x)).bfloat16()
    history = []
    for u, v in zip(x.unbind(1), y.unbind(1), strict=True):
        if method == "recurrent":
            new = s.update_mean(state.float(), u, v, sigma)
        else:
            new = direct(state.float(), u, v, sigma, method == "ordered")
        if new.dtype != torch.float32:
            raise ArithmeticError("promotion")
        state = new.bfloat16()
        history.append(state)
    all_states = torch.stack(history, 1)
    flat = all_states.flatten(0, 1).float()
    lt = flat[:, :, :3]
    p = lt.mT @ lt
    wide = lt.double()
    shape = x.shape[:2]
    result = t.Trace(
        all_states[:, :, :, 3].float(),
        (~(t.finite(flat) & t.finite(p))).view(shape),
        t.pd_failed(p).view(shape),
        t.pd_failed(wide.mT @ wide).view(shape),
        torch.zeros(shape, dtype=torch.bool),
        state[0].numel() * state.element_size(),
    )
    return result, all_states


def compare(ref, refstates, result, states):
    common = torch.isfinite(ref) & torch.isfinite(result)
    diff = common & ((ref >= 0) != (result >= 0))
    bits = refstates.view(torch.int16) != states.view(torch.int16)
    return {
        "different_state_tools": int(bits.flatten(1).any(1).sum()),
        "different_final_states": int(bits[:, -1].flatten(1).any(1).sum()),
        "sign_differences": int(diff.sum()),
        "uncomparable": int((~common).sum()),
        "different_tools": int(diff.any(1).sum()),
    }


def grade(result, q, ref, data, basis, n):
    scores = t.answers(result, q)
    reference = t.answers(ref, data.q)
    valid = torch.isfinite(scores)
    comparable = valid & torch.isfinite(reference)
    mismatch = comparable & ((scores >= 0) != (reference >= 0))
    errors = mismatch | ~comparable
    hits = valid & ((scores >= 0) == (data.target >= 0))
    pairs = hits.all(1)
    unstable = (result.nonfinite | result.pd_fail | result.wide_fail).any(1)
    mean = result.means.double()
    if basis is not None:
        mean = rotate(mean, basis.double().mT)
    err = (mean - ref.means).abs()
    out = {
        "tools": len(scores),
        "state_bytes": result.state_bytes,
        "unstable_tools": int(unstable.sum()),
        "errors": int(errors.sum()),
        "different": int(mismatch.sum()),
        "errors_any": int(errors.any(1).sum()),
        "pair_hit": int(pairs.sum()),
        "pair_stable_hit": int((pairs & ~unstable).sum()),
        "errors_by_environment": errors.reshape(-1, n, 2).sum((1, 2)).tolist(),
        "pairs_by_environment": pairs.reshape(-1, n).sum(1).tolist(),
    }
    for name in ("nonfinite", "pd_fail", "wide_fail"):
        a = getattr(result, name)
        out[name + "_tools"] = int(a.any(1).sum())
        out[name + "_steps"] = int(a.sum())
    for i, tag in enumerate(("axis", "random")):
        out[tag + "_errors"] = int(errors[:, i].sum())
        out[tag + "_hit"] = int(hits[:, i].sum())
        out[tag + "_uncomparable"] = int((~comparable[:, i]).sum())
    for tag, values in (("last", err[:, -1]), ("all", err)):
        out.update({tag + "_" + k: v for k, v in t.maxima(values).items()})
    return out, scores


def study(rows, n=128):
    cal, data = draw(rows, n)
    basis = pca(cal)
    ref = t.run(data, "recurrent", torch.float64)
    stats = {"reference": grade(ref, data.q, ref, data, None, n)[0]}
    differences = {}
    for coord, matrix in (("given", None), ("pca", basis)):
        x, q = data.x.float(), data.q.float()
        if matrix is not None:
            x, q = rotate(x, matrix), rotate(q, matrix)
        for method in METHODS:
            result, states = trace(x, data.y.float(), data.sigma, method)
            name = coord + "_" + method
            stats[name], scores = grade(result, q, ref, data, matrix, n)
            if method == "recurrent":
                original = scores, states
            else:
                differences[name] = compare(*original, scores, states)
    checks = {
        method: s.contrast(stats["pca_" + method], stats["given_" + method])
        for method in METHODS
    }
    return {
        "seeds": rows,
        "scores": stats,
        "vs_recurrent": differences,
        "effects": checks,
        "passed": checks["recurrent"]["passed"],
        "basis_bytes_per_environment": basis[0].numel() * basis.element_size(),
        "calibration_bytes_if_retained": cal[0].numel() * cal.element_size(),
        "note": "Original FP64 recurrent reference on the observed hidden axes. Each environment fits centered PCA in FP64 from 64 independent unlabeled vectors. Only the FP32 basis is applied to x and q. Raw means for diagnostics use its transposed matrix in FP64. BF16 stores nine factor and three mean values. Diagnostic traces and temporary tensors excluded. Direct cancels the norm analytically. Ordered is a direct outer product in the same arithmetic order as the recurrence. State differences are bitwise. Errors count both queries, including invalid comparisons. Zero scores are positive. Stable hits exclude tools failing finiteness or covariance Cholesky in either computation or widened precision. The primary test compares PCA with given coordinates using the recurrence.",
    }


if __name__ == "__main__":
    f.o.t.setup()
    print(
        json.dumps(
            study(schedule(2509001)),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
