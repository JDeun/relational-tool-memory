"""R5152. Split each trust state by observable agreement of two duration models."""

import json
import sys

import rtm_carry_online_budget_gate_capacity as capacity
import rtm_carry_online_budget_gate_witness as witness
import torch

basis = witness.basis
LOCK = "8c2990e9ce58346ff9ab7b11add55de5f8713a04b2cb656be46723cbc5bf5850"


def partition(parts):
    sums = []
    errors = []
    for state, q, group, b, c in parts:
        assert 0 <= state.min() and state.max() < 24
        low = state % 12
        rows = group[:, 0]
        base = basis.compress(low, q, group, b, c)
        pieces = []
        for bit in range(2):
            ix = (state[rows] // 12) == bit
            pieces.append(basis.compress(low, q, group[ix], b[ix], c[ix]))
        for j in range(2):
            errors.append(float((pieces[0][j] + pieces[1][j] - base[j]).abs().max()))
        linear = torch.cat([p[0] for p in pieces], 1)
        square = torch.cat([p[1] for p in pieces], 1)
        sums.append((linear, square))
    # Encode consecutive states as one pair of independent 25-coordinate blocks.
    # No observation belongs to both states, so the off-diagonal blocks are zero.
    linear, square = [torch.stack(xs).mean(0) for xs in zip(*sums, strict=True)]
    diag = linear.new_zeros(24, 12, 50, 50)
    diag[:, :, :25, :25] = square[:, ::2]
    diag[:, :, 25:, 25:] = square[:, 1::2]
    assert max(errors) < 1e-12
    return linear.reshape(24, 12, 50).numpy(), diag.numpy(), max(errors)


def report():
    path = basis.t.path("5151-gate-witness.json")
    assert basis.t.sha(path) == LOCK
    meta = basis.load()
    assert meta["series"][1] == 4920
    panels = [basis.read(i, meta) for i in range(4, 8)]
    target = witness.targets(panels, meta["keys"])
    results = {}
    for a, arm in enumerate(basis.ARMS):
        for mode in ("internal", "direct", "relationOff", "untied"):
            name = f"{arm}/{mode}"
            parts = witness.observations(panels, a, mode, split=True)
            b, c, err = partition(parts)
            r = capacity.solve(b, c, target.numpy())
            if r["status"] != "unresolved":
                r["check"] = witness.verify(r, parts, target, n=24)
                assert r["check"]["error"] < 1e-12
            r["partitionError"] = err
            results[name] = r
            print(
                name, r["status"], r["lower"], r["upper"], file=sys.stderr, flush=True
            )
    return {
        "run": 5152,
        "registration": witness.REG,
        "source": LOCK,
        "keys": meta["keys"],
        "results": results,
        "scipy": capacity.scipy.__version__,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
