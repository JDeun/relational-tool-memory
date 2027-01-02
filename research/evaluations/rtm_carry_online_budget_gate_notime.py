"""R5165. Train with no elapsed-time information and verify the single-table limit."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import rtm_carry_online_budget_gate_clockswap as swap
import torch

REG = "f6bd2fa51a9cb681da7ee7ab70c0d46bebcade6f"
LOCK = "5e64ca780b3df62e83a6dec904e815f14b332aa4fa8dd619759da551cdfb4d33"
basis = swap.basis
fit = swap.clockfit.fit


def train(data, main, gate_type, penalty, audits):
    assert len(data) == 8 and gate_type is swap.GATE
    original = []
    for v in zip(*data, strict=True):
        # Sum the time bins separately within each panel, before optimization.
        x = torch.stack(v)
        assert x.shape[2] == 216
        x = x[:, :, :108] + x[:, :, 108:]
        original.append(x.reshape(2, 4, *x.shape[1:]).mean(1).flatten(0, 1))
    b, c = original
    half = [x * 0.5 for x in original]
    two = gate_type(b.new_zeros(3, 2))
    one = fit.ternary.Gate(b.new_zeros(3, 2))
    origin = one.logits.detach().clone()
    left = torch.optim.Adam(two.parameters(), lr=0.05, eps=1e-8)
    right = torch.optim.Adam(one.parameters(), lr=0.05, eps=2e-8)
    objective = basis.archive.conditional.robust.objective
    mask = main.repeat(2)
    trace = []
    worst = [0.0, 0.0, 0.0]
    for j in range(120):
        left.zero_grad(set_to_none=True)
        right.zero_grad(set_to_none=True)
        z = two.logits
        w = one.logits
        # Equal matrix shapes preserve exact symmetry of the two gradient paths.
        loss = (
            objective(-fit.score(*half, z[:12]) - fit.score(*half, z[12:]), mask)
            + 1e-8 * (z - origin.repeat(2, 1, 1)).square().sum()
            + penalty(z)
        )
        reference = (
            objective(-fit.score(b, c, w), mask) + 2e-8 * (w - origin).square().sum()
        )
        loss.backward()
        reference.backward()
        if j in (0, 39, 79, 119):
            trace.append(float(loss.detach()))
        with torch.no_grad():
            assert torch.equal(z.grad[:12], z.grad[12:])
            assert torch.isfinite(loss) and torch.isfinite(reference)
            gap = (loss - reference).abs().item()
            grad = (2 * z.grad[:12] - w.grad).abs().max().item()
        left.step()
        right.step()
        assert torch.equal(z[:12], z[12:])
        distance = (z[:12] - w).detach().abs().max().item()
        assert distance < 1e-8 and gap < 1e-12 and grad < 1e-12
        worst = [max(v, u) for v, u in zip(worst, (gap, grad, distance), strict=True)]
    audits.append(worst)
    return two.logits.detach().clone(), trace


def report(folder):
    inp = basis.t.path("5164-gate-clockswap.json")
    old = basis.t.path("5156-gate-ternaryfit.json")
    assert (
        basis.t.sha(inp) == LOCK
        and basis.t.sha(old) == swap.clockfit.elapsed.confidence.LOCK
    )
    ref = json.loads(inp.read_text())
    prev = json.loads(old.read_text())
    audits = []

    def control(*args):
        return train(*args, audits=audits)

    with patch.object(fit, "fit", control):
        rec = swap.clockfit.report(folder)
    assert len(audits) == 54
    assert ref["keys"] == prev["keys"] == rec["keys"]
    assert rec["source"] == swap.clockfit.LOCK
    for arm, r in rec["results"].items():
        for mode in basis.MODES[:6]:
            for w in r["weights"][mode]:
                # The entire table is invariant under the clock intervention.
                assert w["logits"][:12] == w["logits"][12:]
        r["improvesSingle"] = swap.clockfit.elapsed.coupled.improved(
            r, prev["results"][arm]
        )
        r["worseThanEarly"] = (
            r["worst"]["internal"]
            > ref["results"][arm]["modes"]["internal"]["alwaysEarly"]["worst"] + 1e-14
        )
    rec.update(
        {
            "run": 5165,
            "registration": REG,
            "source": LOCK,
            "elapsed": swap.clockfit.LOCK,
            "reference": swap.clockfit.elapsed.confidence.LOCK,
            "errors": audits,
            "maxErrors": [max(v) for v in zip(*audits, strict=True)],
        }
    )
    return rec


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(report(args.folder), sort_keys=True, allow_nan=False))
