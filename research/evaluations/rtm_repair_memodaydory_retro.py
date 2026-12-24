"""Exact single-token changes to the last read of a fixed Dory GDP layer."""

import argparse
import json
import math
from pathlib import Path

import rtm_regex_alert as io
import torch
from rtm_repair_memodaydory_model import unit

REG = "c3ccd25480f27ed39fe47ee6e057a76bf105f9fd"
SEEDS = tuple(range(979601, 979609))
PRECISIONS = {"fp64": torch.float64, "fp32": torch.float32}
META = {
    "registration": REG,
    "seeds": list(SEEDS),
    "dtypes": list(PRECISIONS),
    "modes": ["skip", "half", "reverse", "blank", "restore"],
    "shape": [2, 12, 3, 2, 4, 8, 8],
    "benchmarkSeed": 979620,
    "benchmarkLengths": [16, 64],
}


def sample(seed, dtype, length, bench=False):
    """Local reproducible inputs with grouped heads, decay and three writes."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    b, d = (1, 16) if bench else (2, 8)

    def normal(*shape):
        return torch.randn(b, length, *shape, dtype=dtype, generator=rng)

    def uniform(*shape):
        return torch.rand(b, length, *shape, dtype=dtype, generator=rng)

    return (
        normal(2, d),
        normal(3, 2, d),
        normal(3, 4, d),
        -0.1 * uniform(4),
        uniform(3, 4),
    )


def _check(q, k, v, log_g, beta):
    arrays = (q, k, v, log_g, beta)
    if (
        any(
            not isinstance(a, torch.Tensor)
            or a.device.type != "cpu"
            or a.layout != torch.strided
            or a.dtype not in (torch.float64, torch.float32)
            or a.dtype != q.dtype
            or not torch.isfinite(a).all()
            for a in arrays
        )
        or q.ndim != 4
        or v.ndim != 5
    ):
        raise ValueError("Expected finite floating point GDP tensors on CPU")
    b, t, h, d = q.shape
    m, n, f = v.shape[-3:]
    if (
        min(b, t, h, d, m, n, f) < 1
        or n % h
        or k.shape != (b, t, m, h, d)
        or v.shape[:2] != (b, t)
        or log_g.shape != (b, t, n)
        or beta.shape != (b, t, m, n)
        or (log_g > 0).any()
        or (beta < 0).any()
        or (beta > 1).any()
    ):
        raise ValueError("Invalid grouped heads, positions or gates")
    return b, t, h, d, m, n, f


@torch.no_grad()
def adjoint(q, k, v, log_g, beta):
    """Output [batch, mode, edited token, value head, feature] for the last read.

    A counterfactual alters only one token's writes. Subsequent gates, keys and
    values in this layer stay fixed. This is not token deletion or generation.
    """
    b, t, h, d, m, n, f = _check(q, k, v, log_g, beta)
    key = unit(k).repeat_interleave(n // h, dim=-2)
    query = unit(q[:, -1]).repeat_interleave(n // h, dim=-2)
    damp = log_g.exp()
    state = q.new_zeros((b, n, d, f))
    pred = torch.empty_like(v)
    for i in range(t):
        state *= damp[:, i, :, None, None]
        for j in range(m):
            a = key[:, i, j, ..., None]
            p = (state * a).sum(-2)
            pred[:, i, j] = p
            innovation = beta[:, i, j, :, None] * (v[:, i, j] - p)
            state += a * innovation.unsqueeze(-2)
    base = (state * query[..., None]).sum(-2)

    # The query at token i sees all its edits, after all m writes but before
    # propagation through later tokens. Apply each later block's transpose.
    pull = query
    weights = q.new_empty((b, t, m, n))
    for i in reversed(range(t)):
        weights[:, i] = (key[:, i] * pull[:, None]).sum(-1)
        if i:
            for j in reversed(range(m)):
                a = key[:, i, j]
                pull = (
                    pull - a * (a * pull).sum(-1, keepdim=True) * beta[:, i, j, :, None]
                )
            pull = pull * damp[:, i, :, None]

    # Exactly recompute each token's m innovations from its saved prefix.
    # Changed earlier writes shift the later predictions within that token.
    gain = q.new_tensor((0, 0.5, 1, 1, 1))[None, :, None, None, None]
    label = q.new_tensor((1, 1, -1, 0, 1))[None, :, None, None, None]
    result = base[:, None, None].expand(b, 5, t, n, f).clone()
    edits = []
    for j in range(m):
        value = v[:, None, :, j]
        p = pred[:, None, :, j]
        a = key[:, :, j]
        gate = beta[:, None, :, j, :, None]
        updated = p
        for r, difference in enumerate(edits):
            overlap = (a * key[:, :, r]).sum(-1)
            updated = updated + overlap[:, None, :, :, None] * difference
        shift = gain * gate * (label * value - updated) - gate * (value - p)
        result += weights[:, None, :, j, :, None] * shift
        edits.append(shift)
    result /= math.sqrt(d)
    if not torch.isfinite(result).all():
        raise ArithmeticError("Nonfinite final GDP read")
    return result


def scalar():
    q = torch.ones(1, 3, 1, 1, dtype=torch.float64)
    k = q.unsqueeze(2).expand(1, 3, 3, 1, 1)
    v = q.new_tensor([[0, 0, 32], [-4, -4, -4], [-1, 0, 0]]).reshape(1, 3, 3, 1, 1)
    return q, k, v, q.new_full((1, 3, 1), -math.log(2)), q.new_full((1, 3, 3, 1), 0.5)


def inputs():
    for name, dtype in PRECISIONS.items():
        for seed in SEEDS:
            yield f"{name}_{seed}", sample(seed, dtype, 12)
    yield "scalar", scalar()
    for length in META["benchmarkLengths"]:
        yield f"bench_{length}", sample(979620, torch.float32, length, bench=True)


def capture(folder):
    io.save(
        folder / "retro.json",
        META,
        {key: adjoint(*args).numpy() for key, args in inputs()},
    )


def grid(folder, seal):
    from rtm_repair_memodaydory_retrocheck import expanded, verify

    path = folder / "retro.json"
    raw = io.load(path, seal)
    if {k: v for k, v in json.loads(path.read_text()).items() if k != "raw"} != META:
        raise ValueError("Unregistered archive")
    counts = {
        name: {"positions": 0, "skipVsBlank": 0, "halfVsMidpoint": 0}
        for name in PRECISIONS
    }
    records = {}
    for key, args in inputs():
        read = torch.from_numpy(raw[key])
        copy = adjoint(*args)
        if read.dtype != copy.dtype or not torch.equal(read, copy):
            raise ValueError("Recomputed final reads differ from the seal")
        if key.startswith("bench_"):
            # Avoid the quadratic sequence workspace of parallel() on 5*T
            # simultaneous full replays in the separate timing fixtures.
            replay = expanded(*args)
            err = float((read - replay).abs().max())
            if not err <= 5e-5:
                raise ArithmeticError("Incorrect benchmark read")
            records[key] = {"recurrent": err}
            continue
        records[key] = verify(args, read)
        if key == "scalar":
            z = read[0, :, 1, 0, 0].tolist()
            if not (z[0] > 0 > z[3] and z[1] < 0 < (z[0] + z[4]) / 2):
                raise ArithmeticError("Expected different signs")
            continue
        name = key.split("_")[0]
        out = counts[name]
        out["positions"] += read.shape[0] * read.shape[2]
        out["skipVsBlank"] += int(
            ((read[:, 0] - read[:, 3]).abs().amax((-1, -2)) > 1e-5).sum()
        )
        out["halfVsMidpoint"] += int(
            (
                (read[:, 1] - (read[:, 0] + read[:, 4]) * 0.5).abs().amax((-1, -2))
                > 1e-5
            ).sum()
        )
    if set(raw) != set(records):
        raise ValueError("Unexpected record")
    return {
        "registration": REG,
        "seal": seal,
        "verified": True,
        "counts": counts,
        "errors": records,
        "scalar": raw["scalar"][0, :, 1, 0, 0].tolist(),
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
