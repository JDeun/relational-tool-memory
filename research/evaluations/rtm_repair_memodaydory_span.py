"""Ignore a contiguous span of GDP updates, with the elapsed time intact."""

import argparse
import json
import math
from pathlib import Path

import rtm_regex_alert as io
import torch
from rtm_repair_memodaydory_model import unit
from rtm_repair_memodaydory_retro import PRECISIONS, _check, sample

REG = "1ab604e26c302407d4c5e36bb1c0a51bbaa2e10e"
SEEDS = tuple(range(979701, 979709))
META = {
    "registration": REG,
    "seeds": list(SEEDS),
    "dtypes": list(PRECISIONS),
    "interval": "[left,right) all gates zero, decay unchanged",
    "shape": [2, 12, 3, 2, 4, 8, 8],
    "benchmarkSeed": 979720,
    "benchmarkLengths": [16, 64],
    "benchmarkEmpty": False,
    "columns": ["joint", "sum"],
}


def windows(length, bench=False):
    if type(length) is not int or length <= 0 or type(bench) is not bool:
        raise ValueError("Require a positive token count and a Boolean")
    return tuple(
        (i, j) for i in range(length + 1) for j in range(i + int(bench), length + 1)
    )


def _groups(items, t):
    if not isinstance(items, tuple) or not items:
        raise ValueError("Nonempty interval tuple required")
    groups = [[] for _ in range(t + 1)]
    for out, pair in enumerate(items):
        if (
            not isinstance(pair, tuple)
            or len(pair) != 2
            or any(type(i) is not int for i in pair)
            or not 0 <= pair[0] <= pair[1] <= t
        ):
            raise ValueError("Invalid half-open interval")
        groups[pair[0]].append((out, pair[1]))
    if len(set(items)) != len(items):
        raise ValueError("Duplicate interval")
    return groups


@torch.no_grad()
def sweep(inputs, windows):
    """Compute all final reads without storing T copies of the memory matrix.

    At boundary r, the final read from any incoming state S is u_r^T S + b_r,
    before 1/sqrt(d).  Assume fixed queries, keys, values and gates outside
    [l,r).  The incoming state after skipping writes is damp(l,r)*S_l.
    """
    if not isinstance(inputs, tuple) or len(inputs) != 5:
        raise ValueError("Require five GDP inputs")
    b, t, h, d, m, n, f = _check(*inputs)
    groups = _groups(windows, t)
    q, k, v, log_g, beta = inputs
    key = unit(k).repeat_interleave(n // h, dim=-2)
    damp = log_g.exp()

    # Compose the affine suffix backwards, without inverting a gate.
    u = q.new_empty((b, t + 1, n, d))
    offset = q.new_zeros((b, t + 1, n, f))
    u[:, t] = unit(q[:, -1]).repeat_interleave(n // h, dim=-2)
    for i in reversed(range(t)):
        row = u[:, i + 1]
        bias = offset[:, i + 1]
        for j in reversed(range(m)):
            a = key[:, i, j]
            gain = (row * a).sum(-1) * beta[:, i, j]
            bias = bias + gain[..., None] * v[:, i, j]
            row = row - a * gain[..., None]
        u[:, i] = row * damp[:, i, :, None]
        offset[:, i] = bias

    state = q.new_zeros((b, n, d, f))
    answer = q.new_empty((b, len(windows), n, f))
    for i, group in enumerate(groups):
        if group:
            dst, ends = zip(*group, strict=True)
            end = torch.tensor(ends, dtype=torch.long)
            # Accumulate from the left boundary. Subtracting distant prefix
            # logs could erase small decays after a large earlier reset.
            clock = log_g[:, i : max(ends)].cumsum(1)
            clock = torch.cat([log_g.new_zeros((b, 1, n)), clock], dim=1)
            scale = clock.index_select(1, end - i).exp()
            reads = torch.einsum("bwnd,bndf->bwnf", u.index_select(1, end), state)
            answer[:, list(dst)] = (
                offset.index_select(1, end) + scale[..., None] * reads
            )
        if i < t:
            state *= damp[:, i, :, None, None]
            for j in range(m):
                a = key[:, i, j, ..., None]
                prediction = (state * a).sum(-2)
                state += a * (
                    beta[:, i, j, :, None] * (v[:, i, j] - prediction)
                ).unsqueeze(-2)
    answer /= math.sqrt(d)
    if not torch.isfinite(answer).all():
        raise ArithmeticError("Nonfinite span read")
    return answer


def _sum(single, original, items):
    """Use FP64 for summing effects, even for FP32 input."""
    delta = single.double() - original.double()[:, None]
    return torch.stack([original.double() + delta[:, l:r].sum(1) for l, r in items], 1)


def _scalar():
    q = torch.ones(1, 3, 1, 1, dtype=torch.float64)
    k = q.unsqueeze(2).expand(1, 3, 3, 1, 1)
    v = q.new_tensor([[0, 0, 8], [-2, -2, -2], [-2, -2, -2]]).reshape(1, 3, 3, 1, 1)
    return q, k, v, q.new_full((1, 3, 1), -math.log(2)), q.new_full((1, 3, 3, 1), 0.5)


def _cases():
    for name, dtype in PRECISIONS.items():
        for seed in SEEDS:
            yield f"{name}_{seed}", sample(seed, dtype, 12), windows(12)
    yield "scalar", _scalar(), windows(3)
    for t in META["benchmarkLengths"]:
        yield (
            f"bench_{t}",
            sample(979720, torch.float32, t, bench=True),
            windows(t, bench=True),
        )


def _forecast(inputs, items):
    joint = sweep(inputs, items)
    if (0, 0) not in items:
        return {"joint": joint}
    t = inputs[0].shape[1]
    single = joint[:, [items.index((i, i + 1)) for i in range(t)]]
    original = joint[:, items.index((t, t))]
    return {"joint": joint, "sum": _sum(single, original, items)}


def capture(folder):
    arrays = {}
    for name, inputs, items in _cases():
        for column, values in _forecast(inputs, items).items():
            arrays[f"{name}_{column}"] = values.numpy()
    io.save(folder / "span.json", META, arrays)


def grid(folder, seal):
    from rtm_repair_memodaydory_model import recurrent
    from rtm_repair_memodaydory_retro import adjoint
    from rtm_repair_memodaydory_spancheck import replay, verify

    path = folder / "span.json"
    data = io.load(path, seal)
    if {k: v for k, v in json.loads(path.read_text()).items() if k != "raw"} != META:
        raise ValueError("Unregistered archive")
    errors = {}
    counts = {
        dt: {group: [0, 0, 0] for group in ("empty", "one", "multiple")}
        for dt in PRECISIONS
    }
    for name, inputs, items in _cases():
        pred = _forecast(inputs, items)
        for column, values in pred.items():
            saved = torch.from_numpy(data.pop(f"{name}_{column}"))
            if saved.dtype != values.dtype or not torch.equal(saved, values):
                raise ValueError("Reproduction failed")
        exact = pred["joint"]
        if name.startswith("bench_"):
            err = float((replay(inputs, items) - exact).abs().max())
            if not err <= 5e-5:
                raise ArithmeticError("Benchmark outputs differ")
            errors[name] = {"recurrent": err}
            continue
        result = errors[name] = verify(inputs, items, exact)
        # Independently reconstruct the additive baseline from the previous
        # single-token adjoint and a sequential unmodified final read.
        orig = recurrent(*inputs)[:, -1]
        single = adjoint(*inputs)[:, 0]
        approximate = pred["sum"]
        reference = _sum(single, orig, items)
        empty = [i for i, (l, r) in enumerate(items) if l == r]
        result["restore"] = float((exact[:, empty] - orig[:, None]).abs().max())
        result["sumCheck"] = float((reference - approximate).abs().max())
        tol = 1e-9 if exact.dtype == torch.float64 else 5e-5
        if not max(result.values()) <= tol:
            raise ArithmeticError("Invalid restoration or baseline")
        if name == "scalar":
            scalar = {
                f"{l}:{r}": [float(exact[0, i, 0, 0]), float(approximate[0, i, 0, 0])]
                for i, (l, r) in enumerate(items)
            }
            if not scalar["1:3"][0] > 0 > scalar["1:3"][1]:
                raise ArithmeticError("Missing sign reversal")
            continue
        diff = ((exact - approximate).abs() > 1e-5).any(dim=(-1, -2))
        flip = (
            (exact.abs() > 1e-5)
            & (approximate.abs() > 1e-5)
            & ((exact > 0) != (approximate > 0))
        ).any(dim=(-1, -2))
        dt = name.split("_")[0]
        for i, (l, r) in enumerate(items):
            row = counts[dt][("empty", "one", "multiple")[min(r - l, 2)]]
            row[0] += exact.shape[0]
            row[1] += int(diff[:, i].sum())
            row[2] += int(flip[:, i].sum())
    if data:
        raise ValueError("Unexpected predictions")
    return {
        "registration": REG,
        "seal": seal,
        "verified": True,
        "counts": counts,
        "columns": ["intervals", "different", "opposite"],
        "errors": errors,
        "scalar": scalar,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("folder", type=Path)
    audit = sub.add_parser("grid")
    audit.add_argument("folder", type=Path)
    audit.add_argument("seal")
    opts = parser.parse_args()
    torch.set_num_threads(1)
    if opts.cmd == "capture":
        capture(opts.folder)
    else:
        print(json.dumps(grid(opts.folder, opts.seal), allow_nan=False, sort_keys=True))
