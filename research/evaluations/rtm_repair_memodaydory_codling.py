"""CODLING. Three contextual fields, two source choices and a shared finish."""

import json
from typing import NamedTuple

import torch
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_wake import fixture

TOL = 1e-9
LAYER = "model.layers.2."
MIX = LAYER + "mixer."
NAMES = tuple(MIX + name + "_proj" for name in "vkqabz")


class Prepared(NamedTuple):
    residual: torch.Tensor
    columns: tuple

    def select(self, indices):
        return Prepared(
            self.residual[:, indices], tuple(v[:, indices] for v in self.columns)
        )


def prepare(net, fields):
    """Only pointwise operations. No convolution or causal state crosses modes."""
    x = net.layer(fields, 1)
    u = net.norm(x) * net.w[LAYER + "norm.weight"]
    return Prepared(x, tuple(net.linear(name, u) for name in NAMES))


class Projected(Dory):
    """Use native Dory.mix for all operations after the six input projections."""

    def __init__(self, net, bank):
        super().__init__(net.c, net.w, net.gdp)
        self.pending = dict(zip(NAMES, bank.columns, strict=True))

    def linear(self, name, x):
        if name == MIX + "out_proj":
            return super().linear(name, x)
        return self.pending.pop(name)


def finish(net, bank):
    reader = Projected(net, bank)
    # The already normalized and projected inputs are supplied by linear().
    # mix uses its first argument only for shape and calls to that method.
    x = bank.residual
    y = x + reader.mix(x, MIX, net.c["layer_types"][2])
    if reader.pending:
        raise ArithmeticError("some projections were not used")
    return y


def revise(net, new_field, ending):
    """Keep the finish's input projections, never its contextualized output."""
    head = prepare(net, new_field)
    if head.residual.size(1) != 1 or ending.residual.size(1) != 1:
        raise ValueError("one source and one finish required")
    pair = Prepared(
        torch.cat((head.residual, ending.residual), 1),
        tuple(
            torch.cat((a, b), 1)
            for a, b in zip(head.columns, ending.columns, strict=True)
        ),
    )
    return finish(net, pair)


def native(net, fields, role):
    return net.layer(net.layer(fields[:, [role, 2]], 1), 2)


def same(x, y):
    return torch.equal(
        x.contiguous().view(torch.int64), y.contiguous().view(torch.int64)
    )


def exact_cases(x, y):
    bits = x.contiguous().view(torch.int64) == y.contiguous().view(torch.int64)
    return int(bits.flatten(1).all(1).sum())


def errors(left, right):
    if (
        left.shape != right.shape
        or left.dtype != torch.float64
        or right.dtype != torch.float64
    ):
        raise ValueError("expected two equal-shaped FP64 panels")
    delta = (left - right).abs()
    if not torch.isfinite(delta).all():
        raise ArithmeticError("nonfinite comparison")
    by_row = delta.amax(-1)
    return {
        "cases": len(left),
        "different": int((by_row.amax(1) > TOL).sum()),
        "source_different": int((by_row[:, 0] > TOL).sum()),
        "finish_different": int((by_row[:, 1] > TOL).sum()),
        "max_error": float(delta.max()),
        "max_source_error": float(by_row[:, 0].max()),
        "max_finish_error": float(by_row[:, 1].max()),
    }


def verify(net, fields):
    if fields.ndim != 3 or fields.shape[1:] != (3, 8) or fields.dtype != torch.float64:
        raise ValueError("three width-eight FP64 fields required")
    canonical = fields.clone()
    bank = prepare(net, fields)
    full = net.layer(net.layer(fields, 1), 2)
    ending = bank.select([2])
    rows = []
    for role in (0, 1):
        source = 1 - role
        reference = native(net, fields, role)
        selected = bank.select([role, 2])
        shared = finish(net, selected)
        # An independent pre-convolution check, excluded from the path ledger.
        separate = prepare(net, fields[:, [role, 2]])
        late = full[:, [role, 2]]
        # Fresh replay for a changed role, without borrowing a peer's output.
        changed = native(net, fields, source)
        stale = changed.clone()
        stale[:, 1] = reference[:, 1]
        before, edited, undo, again = [
            revise(net, fields[:, [k]], ending) for k in (role, source, role, source)
        ]
        checks = {
            "shared_mlp": errors(selected.residual, separate.residual),
            "shared_projections": errors(
                torch.cat(selected.columns, -1), torch.cat(separate.columns, -1)
            ),
            "shared": errors(shared, reference),
            "late": errors(late, reference),
            "stale": errors(stale, changed),
            "baseline": errors(before, reference),
            "edited": errors(edited, changed),
            "undo": errors(undo, reference),
            "again": errors(again, changed),
            "cached_edit": errors(finish(net, bank.select([source, 2])), changed),
        }
        rows.append(
            {
                "role": role,
                "checks": checks,
                "exact_undo": same(before, undo),
                "exact_reapply": same(edited, again),
                "exact_undo_cases": exact_cases(before, undo),
                "exact_reapply_cases": exact_cases(edited, again),
            }
        )
    if not same(fields, canonical):
        raise ArithmeticError("original fields mutated")
    return rows


def pool(results):
    pooled = {}
    for name in results[0]["checks"]:
        values = [r["checks"][name] for r in results]
        pooled[name] = {
            key: (max if key.startswith("max_") else sum)(v[key] for v in values)
            for key in values[0]
        }
    return {
        "checks": pooled,
        "exact_undo_cases": sum(r["exact_undo_cases"] for r in results),
        "exact_reapply_cases": sum(r["exact_reapply_cases"] for r in results),
        "shared_and_edits_pass": all(
            row["different"] == 0
            for name, row in pooled.items()
            if name not in ("late", "stale")
        )
        and all(r["exact_undo"] and r["exact_reapply"] for r in results),
        "late_counterexample": pooled["late"]["different"] > 0,
        "stale_counterexample": pooled["stale"]["different"] > 0,
    }


def cost(mlp, project, causal):
    """Row counts for one original input. MAC totals cover dense maps only."""
    rows = {"up": mlp, "down": mlp, **{k: project for k in "vkqabz"}, "out": causal}
    widths = {
        "up": 13,
        "down": 13,
        "v": 24,
        "k": 18,
        "q": 6,
        "a": 4,
        "b": 12,
        "z": 8,
        "out": 8,
    }
    return {
        "projection_rows": rows,
        "mlp_rows": mlp,
        "preconvolution_rows": project,
        "causal_rows": causal,
        "dense_macs": sum(8 * widths[k] * n for k, n in rows.items()),
        "padded_conv_tap_products": causal * 48 * 4,
        "householder_head_updates": causal * 4 * 3,
        "query_head_reads": causal * 4,
    }


def ledger():
    storage = {
        "l0_all_fields": 24,
        "l0_one_source_and_finish": 16,
        "l1_all_fields": 24,
        "projected_all_fields_including_residual": 3 * (8 + 72),
        "projected_finish_only_including_residual": 8 + 72,
        "projected_finish_plus_both_l0_sources": 8 + 72 + 2 * 8,
        "late_all_three_outputs": 24,
        "selected_two_output_rows": 16,
        "both_two_row_outputs_if_archived": 32,
    }
    return {
        "common_layer0": cost(0, 3, 3),
        "one_mode": {
            "l0_direct": cost(0, 0, 0),
            "two_rows": cost(2, 2, 2),
            "shared_on_demand": cost(2, 2, 2),
            "shared_eager": cost(3, 3, 2),
            "late": cost(3, 3, 3),
        },
        "two_modes": {
            "l0_direct": cost(0, 0, 0),
            "two_rows": cost(4, 4, 4),
            "shared": cost(3, 3, 4),
            "late": cost(3, 3, 3),
        },
        "one_correction": {
            "l0_direct_from_all_fields": cost(0, 0, 0),
            "two_rows_from_all_fields": cost(2, 2, 2),
            "from_cached_finish_and_l0_source": cost(1, 1, 2),
            "from_projected_all_fields": cost(0, 0, 2),
            "late_from_all_three_outputs": cost(0, 0, 0),
        },
        "retained_alternatives": {
            k: {"fp64": n, "bytes": 8 * n} for k, n in storage.items()
        },
        "note": "Costs per original three-field example. Add common layer 0 once. All other rows count only subsequent work. A correction changes one role. Undo and reapply charge the same per update when both sources remain available. Fully projected fields contain the layer 1 residual and six raw layer 2 projections. Alternative storage counts exclude model weights, indices, readout, scratch, validation copies and paired outputs unless explicitly indicated. Dense MACs exclude convolution, recurrence, normalization, gating, activations, residuals and indexing. Late and direct zero-cost reselection preserves only those paths' own semantics. No timing or peak-memory claim.",
    }


@torch.inference_mode()
def trial(seed):
    cfg, weights, ids = fixture(seed, rows=32, length=3)
    net = Dory(cfg, weights, backend=recurrent)
    fields = net.layer(weights["model.embed_tokens.weight"][ids], 0)
    return {"seed": seed, "modes": verify(net, fields)}


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    networks = [trial(seed) for seed in range(3101001, 3101009)]
    summary = pool([mode for network in networks for mode in network["modes"]])
    print(
        json.dumps(
            {
                "tolerance": TOL,
                "networks": networks,
                "summary": summary,
                "costs": ledger(),
                "independent_inputs": 8 * 32,
                "paired_mode_cases": 8 * 32 * 2,
            },
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
