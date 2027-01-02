"""Mechanism screen on a small frozen Dory fixture with no real data or labels."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_head_toy import fixture
from rtm_repair_memodaydory_model import Dory
from rtm_repair_memodaydory_slot_model import forward

REG = "ae33d227cd74b9768f81a28670ea875a001d41f1"
SEEDS = [list(range(s, s + 32)) for s in (990201, 990301)]
META = {
    "registration": REG,
    "synthetic": True,
    "answers": False,
    "seeds": SEEDS,
    "scores": ["slots", "output", "virtual", "neutral", "reversed", "plus", "minus"],
}


@torch.no_grad()
def group(seed, dtype):
    cfg, w, _, _, _ = fixture(torch.float64, seed)
    model = Dory(cfg, {k: v.to(dtype) for k, v in w.items()})
    rng = torch.Generator().manual_seed(seed)

    def normal(*size):
        return torch.randn(*size, dtype=torch.float64, generator=rng)

    x = normal(8, 8).to(dtype)
    history = normal(8, 2, 8).to(dtype)
    read = normal(8)
    q = (torch.arange(8, dtype=dtype) - 3.5) / 4
    active, y = forward(model, x, history, q)
    h0, neutral = forward(model, x, history, q * 0)
    _, plus = forward(model, x, history, torch.ones_like(q))
    _, minus = forward(model, x, history, -torch.ones_like(q))
    _, negative = forward(model, x, history, -q)
    a, b = forward(model, x, history.flip(1), -q)
    again, restored = forward(model, x, history, q)
    if not torch.equal(y, restored) or not torch.equal(again, active):
        raise ArithmeticError("Replay changed")
    ref = model.layer(torch.cat((history, x[:, None]), dim=1), 12)
    expected = model.layer(ref, 13)
    tol = 1e-12 if dtype == torch.float64 else 2e-6
    deviations = []
    for left, right in (
        (h0, ref[:, -1]),
        (neutral, expected[:, -1]),
        (a, active),
        (b, y),
    ):
        torch.testing.assert_close(left, right, atol=tol, rtol=tol)
        deviations.append((left - right).abs().max().item())

    def score(z):
        return F.normalize(z.double(), dim=-1) @ read

    output = ((1 + q.double()) * score(plus) + (1 - q.double()) * score(minus)) / 2
    virtual = neutral.double() + active.double() - h0.double()
    scores = torch.stack(
        [
            score(y),
            output,
            score(virtual),
            score(neutral),
            score(negative),
            score(plus),
            score(minus),
        ]
    )
    if not torch.isfinite(scores).all():
        raise ArithmeticError("Nonfinite scores")
    return scores.numpy(), np.array(deviations)


def generate():
    scores = []
    checks = []
    for panel in SEEDS:
        batches = []
        errors = []
        for seed in panel:
            reps = [group(seed, t) for t in (torch.float64, torch.float32)]
            batches.append(np.stack([v[0] for v in reps]))
            errors.append(np.stack([v[1] for v in reps]))
        scores.append(np.stack(batches))
        checks.append(np.stack(errors))
    return {"scores": np.stack(scores), "errors": np.stack(checks)}


def compare(data):
    result = []
    for panel, errors in zip(data["scores"], data["errors"], strict=True):
        baseline = panel[:, 0, 0]
        mismatch = (panel[:, 0] > 0) != (panel[:, 1] > 0)
        diff = baseline[:, None] - panel[:, 0]
        changes = ((baseline[:, None] > 0) != (panel[:, 0] > 0)).sum(axis=(0, 2))
        result.append(
            {
                "rows": int(baseline.size),
                "changed": dict(zip(META["scores"], changes.tolist(), strict=True)),
                "precisionChanges": mismatch.sum(axis=(0, 2)).tolist(),
                "maxError": errors.max(axis=(0, 2)).tolist(),
                "medianAbsoluteDifference": np.median(abs(diff), axis=(0, 2)).tolist(),
                "screen": bool(
                    changes[1] > 0 and changes[2] > 0 and not mismatch.any()
                ),
            }
        )
    return {
        "panels": result,
        "passes": all(r["screen"] for r in result),
        "performanceClaim": False,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    file = Path(sys.argv[2]) / "mechanism.json"
    data = generate()
    if sys.argv[1] == "generate":
        io.save(file, META, data)
    elif sys.argv[1] == "score":
        raw = io.load(file, sys.argv[3])
        if json.loads(file.read_text()) != {
            **META,
            "raw": io.sha(file.with_suffix(".npz")),
        }:
            raise ValueError("Mismatch")
        if set(raw) != set(data) or any(
            raw[k].tobytes() != v.tobytes() for k, v in data.items()
        ):
            raise ArithmeticError("Replay mismatch")
        print(json.dumps(compare(raw), indent=2, sort_keys=True, allow_nan=False))
    else:
        raise ValueError("Bad stage")
