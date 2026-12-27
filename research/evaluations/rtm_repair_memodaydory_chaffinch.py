"""CHAFFINCH. Separate recurrent and convolutional propagation at layer two.

The cut follows token 5. A single untouched suffix feeds each of the four
continuations. Only the two boundary state components can differ. Compare
each partial state replacement with a separate, uninterrupted Dory pass.
"""

import json
from typing import NamedTuple

import torch
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_swamphen import Memory, advance, maxabs, same
from rtm_repair_memodaydory_wake import fixture

SEEDS = range(3901101, 3901109)
STARTS = (6, 8, 11)
FIRST = 2
CUT = 6
TOL = 1e-9


class Run(NamedTuple):
    gated: torch.Tensor
    mlp: torch.Tensor
    full: torch.Tensor
    prefix: torch.Tensor
    boundary: Memory
    suffix: torch.Tensor
    final: Memory


class Paths(NamedTuple):
    none: torch.Tensor
    matrix: torch.Tensor
    history: torch.Tensor
    both: torch.Tensor


def write(h0, sign):
    """SKYLARK sign is relative to the original state, never a previous edit."""
    if sign not in (-1, 0, 1) or h0.ndim != 3 or h0.size(1) <= CUT:
        raise ValueError("Expected a sign and a nonempty suffix")
    result = h0.clone()
    if sign:
        delta = h0[:, FIRST] - h0[:, CUT - 1]
        rms = (delta.square().mean(-1, keepdim=True) + 1e-5).sqrt()
        result[:, CUT - 1] *= 1 + sign * 0.5 * torch.tanh(delta / rms)
    return result


def run(net, h0, sign):
    gated = write(h0, sign)
    mlp = net.layer(gated, 1)
    full = net.layer(mlp, 2)
    prefix, boundary = advance(net, mlp[:, :CUT])
    suffix, final = advance(net, mlp[:, CUT:], boundary)
    return Run(gated, mlp, full, prefix, boundary, suffix, final)


def tensors(branch):
    return (
        branch.gated,
        branch.mlp,
        branch.full,
        branch.prefix,
        *branch.boundary,
        branch.suffix,
        *branch.final,
    )


def replace(net, plain, edited):
    """The pointwise MLP must leave everything past the write unchanged."""
    tail = plain.mlp[:, CUT:]
    if not same((tail,), (edited.mlp[:, CUT:],)):
        raise ArithmeticError("MLP suffix changed before the layer-two cut")
    a, b = plain.boundary, edited.boundary
    matrix, _ = advance(net, tail, Memory(b.matrix, a.history))
    history, _ = advance(net, tail, Memory(a.matrix, b.history))
    # The two matched corners were already independently continued in run().
    return Paths(plain.suffix, matrix, history, edited.suffix)


def changed(delta):
    """Count affected rows, with optional leading sign axis."""
    return int((delta.abs().amax(-1) > TOL).sum())


def effects(plain, full, paths):
    """Reduce one readout. Every tensor except plain has sign axis (+, -)."""
    if full.shape != (2, *plain.shape) or any(x.shape != full.shape for x in paths):
        raise ValueError("Unmatched sign pairs")
    delta = full - plain
    m = paths.matrix - paths.none
    c = paths.history - paths.none
    error = delta - (m + c)
    diffs = {
        "noneError": paths.none - plain,
        "bothError": paths.both - full,
        "matrixError": paths.matrix - full,
        "historyError": paths.history - full,
        "fullDelta": delta,
        "matrixDelta": m,
        "historyDelta": c,
        "interaction": error,
        "signDifference": full[0] - full[1],
        "signAsymmetry": delta[0] + delta[1],
    }
    # For each vector compare its maximum absolute coordinate to tolerance.
    # First eight counts cover two signs. The last two compare paired signs.
    out = {"rows": len(plain), "signedRows": 2 * len(plain)}
    for name, diff in diffs.items():
        out[name + "Rows"] = changed(diff)
        out[name + "Max"] = maxabs(diff)
        out[name + "Mean"] = diff.abs().amax(-1).mean().item()
    out["positiveChanged"] = changed(delta[0])
    out["negativeChanged"] = changed(delta[1])
    return out


def readouts(plain, edited, paths, starts):
    """Read a three-token field mean, its last token, and the sequence end."""
    baseline = plain.full[:, CUT:]
    reference = torch.stack([branch.full[:, CUT:] for branch in edited])
    packed = Paths(*(torch.stack(xs) for xs in zip(*paths, strict=True)))

    def measure(read):
        return effects(
            read(baseline), read(reference), Paths(*(read(v) for v in packed))
        )

    by_start = {}
    for pos in starts:
        begin = pos - CUT
        if begin < 0 or begin + 3 > baseline.size(1):
            raise ValueError("A complete later command must follow the cut")
        by_start[str(pos)] = {
            "mean": measure(lambda t, i=begin: t[..., i : i + 3, :].mean(-2)),
            "end": measure(lambda t, i=begin: t[..., i + 2, :]),
        }
    return by_start, measure(lambda t: t[..., -1, :])


def compare(net, x, starts=STARTS):
    if x.dtype != torch.float64:
        raise ValueError("FP64 input required")
    h0 = net.layer(x, 0)
    saved = h0.clone()
    plain, plus, minus = (run(net, h0, z) for z in (0, 1, -1))
    branches = (plain, plus, minus)
    snapshot = tuple(v.clone() for branch in branches for v in branch.boundary)
    paths = [replace(net, plain, branch) for branch in (plus, minus)]
    by_start, last = readouts(plain, (plus, minus), paths, starts)
    undo, again, reverse = (run(net, h0, z) for z in (0, 1, -1))
    paired = (replace(net, undo, again), replace(net, undo, reverse))

    def separate(b):
        return maxabs(torch.cat((b.prefix, b.suffix), dim=1) - b.full)

    none_error = separate(plain)
    both_error = max(separate(plus), separate(minus))
    gate_error = maxabs(plus.gated + minus.gated - 2 * h0)
    readout_error = max(
        max(v["bothErrorMax"], v["noneErrorMax"])
        for v in (last, *(field for row in by_start.values() for field in row.values()))
    )
    return {
        "rows": len(x),
        "signedRows": 2 * len(x),
        "noneMax": none_error,
        "bothMax": both_error,
        "gateSymmetryMax": gate_error,
        "matches": max(none_error, both_error, gate_error, readout_error) <= TOL,
        "withdrawn": same(tensors(plain), tensors(undo)),
        "reapplied": same(tensors(plus), tensors(again))
        and same(tensors(minus), tensors(reverse))
        and all(
            same(before, after) for before, after in zip(paths, paired, strict=True)
        ),
        "unchanged": same((h0,), (saved,))
        and same(snapshot, tuple(v for b in branches for v in b.boundary)),
        "writeChanged": sum(
            changed(b.gated[:, CUT - 1] - h0[:, CUT - 1]) for b in (plus, minus)
        ),
        "matrixChanged": sum(
            changed((b.boundary.matrix - plain.boundary.matrix).flatten(1))
            for b in (plus, minus)
        ),
        "historyChanged": sum(
            changed((b.boundary.history - plain.boundary.history).flatten(1))
            for b in (plus, minus)
        ),
        "byStart": by_start,
        "last": last,
    }


def reduce_effects(rows):
    result = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        if key.endswith("Max"):
            result[key] = max(values)
        elif key.endswith("Mean"):
            # Each input contributes exactly two signs or one sign pair.
            result[key] = sum(
                v * r["rows"] for v, r in zip(values, rows, strict=True)
            ) / sum(r["rows"] for r in rows)
        else:
            result[key] = sum(values)
    return result


def summary(rows):
    counts = ("rows", "signedRows", "writeChanged", "matrixChanged", "historyChanged")
    checks = ("matches", "withdrawn", "reapplied", "unchanged")
    return {
        **{key: sum(r[key] for r in rows) for key in counts},
        **{key: all(r[key] for r in rows) for key in checks},
        **{
            key: max(r[key] for r in rows)
            for key in ("noneMax", "bothMax", "gateSymmetryMax")
        },
        "last": reduce_effects([r["last"] for r in rows]),
        "byStart": {
            k: {
                field: reduce_effects([r["byStart"][k][field] for r in rows])
                for field in ("mean", "end")
            }
            for k in rows[0]["byStart"]
        },
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    for seed in SEEDS:
        cfg, weights, ids = fixture(seed, rows=8, length=16)
        net = Dory(cfg, weights, backend=recurrent)
        x = weights["model.embed_tokens.weight"][ids]
        rows.append({"seed": seed, **compare(net, x)})
    result = {
        "summary": summary(rows),
        "rows": rows,
        "tolerance": TOL,
        "note": (
            "Zero-based positions. The same rows supply each distance and both signs. "
            "Each magnitude is a per-vector maximum absolute coordinate. "
            "Rows count magnitudes above tolerance. Sign comparisons count each pair once. "
            "Interaction is the uninterrupted change less both separate changes. "
            "End denotes the third command token. Last denotes token 15. "
            "Random FP64 fixtures only. No task accuracy, latency, or RSS measurement."
        ),
    }
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
