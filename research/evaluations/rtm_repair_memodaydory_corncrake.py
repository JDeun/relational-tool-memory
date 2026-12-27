"""CORNCRAKE. Expand a normalized quadratic read just after one REDHEAD write.

For the original field sum s and endpoint change d, keep s.a for each
anchor a, s.s and s.d. At a signed edit t, each anchor numerator changes
by t*d.a and the squared norm changes by 2*t*s.d + t*t*d.d. Update s.d
last. Positive field length cancels under L2 normalization. The expanded
path never constructs the modified sum and cannot feed a later layer.
"""

import json
from typing import NamedTuple

import torch
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_swamphen import maxabs, same
from rtm_repair_memodaydory_wake import fixture

SEEDS = range(3801101, 3801109)
FIELDS = ((2, 5), (8, 12))
TOL = 1e-9


def reader(seed):
    # The same eight dense, unit Walsh anchors for every source and seed.
    h = torch.ones((1, 1), dtype=torch.float64)
    for _ in range(3):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    rng = torch.Generator().manual_seed(seed ^ 0x434F524E)
    return h / 8**0.5, torch.randn(8, generator=rng, dtype=h.dtype)


def write(first, last):
    change = first - last
    rms = (change.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    return last * (1 + 0.5 * torch.tanh(change / rms))


def kernel(cosines, weights):
    return ((1 + cosines) / 2).square() @ weights


def score(x, anchors, weights):
    norm = x.norm(dim=-1, keepdim=True)
    if not (norm > 0).all():
        raise ArithmeticError("undefined unit field")
    return kernel((x / norm) @ anchors.T, weights)


def dot(x, y):
    return (x * y).sum(-1, keepdim=True)


class Expansion(NamedTuple):
    projections: torch.Tensor
    squared: torch.Tensor
    cross: torch.Tensor
    shift: torch.Tensor
    size: torch.Tensor

    def edit(self, t):
        return Expansion(
            self.projections + t * self.shift,
            self.squared + 2 * t * self.cross + t * t * self.size,
            self.cross + t * self.size,
            self.shift,
            self.size,
        )

    def read(self, weights, *, frozen=None):
        squared = self.squared if frozen is None else frozen
        if not (squared > 0).all():
            raise ArithmeticError("undefined expanded norm")
        return kernel(self.projections / squared.sqrt(), weights)


def prepare(total, delta, anchors):
    return Expansion(
        total @ anchors.T,
        dot(total, total),
        dot(total, delta),
        delta @ anchors.T,
        dot(delta, delta),
    )


def mismatches(a, b):
    return int(((a > 0) != (b > 0)).sum())


def compare(h, src, anchors, weights):
    first, last = FIELDS[src]
    raw = h[:, last]
    replacement = write(h[:, first], raw)
    delta = replacement - raw
    commands = [slice(start, end + 1) for start, end in FIELDS]
    tokens = h.clone()
    totals = [h[:, sl].sum(1) for sl in commands]
    original = prepare(totals[src], delta, anchors)
    expanded = original

    def copied():
        return torch.stack(
            [score(tokens[:, sl].mean(1), anchors, weights) for sl in commands], 1
        )

    before = copied()
    unchanged = score(totals[1 - src], anchors, weights)
    errors = {"baseline": maxabs(original.read(weights) - before[:, src])}
    signs = mismatches(original.read(weights), before[:, src])
    counts = {}
    for name, t in (("write", 1), ("undo", -1), ("again", 1)):
        tokens[:, last] = replacement if t > 0 else raw
        totals[src] = totals[src] + t * delta
        expanded = expanded.edit(t)
        direct = copied()
        pooled = torch.stack([score(x, anchors, weights) for x in totals], 1)
        parts = [unchanged, unchanged]
        parts[src] = expanded.read(weights)
        projected = torch.stack(parts, 1)
        for kind, value in (("sum", pooled), ("expanded", projected)):
            errors[name + "_" + kind] = maxabs(direct - value)
            signs += mismatches(direct, value)
        for value in (direct, pooled, projected):
            diff = value[:, 1 - src] - before[:, 1 - src]
            errors["unselected"] = max(errors.get("unselected", 0), maxabs(diff))
            signs += mismatches(value[:, 1 - src], before[:, 1 - src])
        if name == "write":
            initial = (direct, pooled, projected)
            selected = direct[:, src]
            wrong = expanded.read(weights, frozen=original.squared)
            counts = {
                "changedScores": int(((selected - before[:, src]).abs() > TOL).sum()),
                "changedSigns": mismatches(selected, before[:, src]),
                "frozenErrors": int(((wrong - selected).abs() > TOL).sum()),
                "frozenSignErrors": mismatches(wrong, selected),
            }
            frozen_error = maxabs(wrong - selected)
        else:
            expected = initial if name == "again" else (before,) * 3
            for i, (value, target) in enumerate(
                zip((direct, pooled, projected), expected, strict=True)
            ):
                errors[f"{name}_replay{i}"] = maxabs(value - target)
                signs += mismatches(value, target)
            if name == "undo" and not same((h,), (tokens,)):
                raise ArithmeticError("token restoration failed")
    if max(errors.values()) > TOL or signs:
        raise ArithmeticError("readout consistency failed")
    return {
        "source": "AB"[src],
        "rows": len(h),
        "errors": errors,
        "counts": {**counts, "signErrors": signs},
        "maxFrozenError": frozen_error,
    }


def summarize(rows):
    errors = {k: max(r["errors"][k] for r in rows) for k in rows[0]["errors"]}
    return {
        "rows": sum(r["rows"] for r in rows),
        **{k: sum(r["counts"][k] for r in rows) for k in rows[0]["counts"]},
        "maxError": max(errors.values()),
        "errors": errors,
        "maxFrozenError": max(r["maxFrozenError"] for r in rows),
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    for seed in SEEDS:
        cfg, w, ids = fixture(seed, rows=8, length=16)
        net = Dory(cfg, w, backend=recurrent)
        h = net.layer(w["model.embed_tokens.weight"][ids], 0)
        anchors, weights = reader(seed)
        for src in (0, 1):
            rows.append({"seed": seed, **compare(h, src, anchors, weights)})
    result = {
        "rows": rows,
        "summary": summarize(rows),
        "bySource": {s: summarize([r for r in rows if r["source"] == s]) for s in "AB"},
        "tolerance": TOL,
        "note": (
            "FP64. Source A and B reuse the same sequences. One row counts one sequence and source. "
            "Changes and frozen-norm errors count the selected command on the first write only. "
            "Correct paths check both scores and strict positive signs on write, undo and reapplication. "
            "Fixed Walsh anchors, Gaussian weights per seed (seed XOR 0x434F524E). "
            "No subsequent layer, timing, memory or task accuracy is measured."
        ),
    }
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
