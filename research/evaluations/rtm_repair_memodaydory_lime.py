"""LIME. Check BF16 storage and policy transitions under independent corrections."""

import json
import sys
from fractions import Fraction
from pathlib import Path

import rtm_repair_memodaydory_kiwi as k
import rtm_repair_memodaydory_lemon as l
import torch


def transitions(pred, truth):
    """Count history-level changes against the same source's original policy."""
    exact = (truth[:, 1:] != truth[:, :1]).any(-1)
    observed = (pred[:, 1:] != pred[:, :1]).any(-1)
    right = (pred == truth).all(-1)
    return {
        "exact_changes": int(exact.sum()),
        "observed_changes": int(observed.sum()),
        "detected_changes": int((observed & exact).sum()),
        "false_changes": int((observed & ~exact).sum()),
        "missed_changes": int((~observed & exact).sum()),
        "correct_after_change": int((exact & right[:, 1:]).sum()),
        "both_correct_on_change": int((exact & right[:, :1] & right[:, 1:]).sum()),
    }


def measure(recovered, moments, truth, centered_policy=None):
    pred = k.policy(recovered.flatten(0, 1)).reshape_as(truth)
    errors = (recovered - moments).abs()
    different = pred != truth

    def counts(cols):
        mismatch = different[:, cols]
        return {
            "rows": errors[:, cols].numel() // 4,
            "max": float(errors[:, cols].max()),
            "action": int(mismatch[..., 0].sum()),
            "answer": int(mismatch[..., 1:].any(-1).sum()),
            "any": int(mismatch.any(-1).sum()),
        }

    result = {
        "original": counts(slice(0, 1)),
        "edits": counts(slice(1, None)),
        "all": counts(slice(None)),
        **transitions(pred, truth),
    }
    if centered_policy is not None:
        result["different_from_centered"] = int((pred != centered_policy).any(-1).sum())
    return result


def snapshot(stack, site, payload, mode):
    """Start at the prefix and read only the BF16 state or the external values."""
    external = mode in ("separate", "centered")
    base, op = l.f.s.base(stack, site)
    delta, layout = l.write(base, op, payload, "separate" if external else mode)
    tokens = torch.full((len(payload), 1), 5, dtype=torch.long)
    state, _ = l.f.s.trace(stack, site, tokens, delta)
    # Remove FP64 roundoff from adding the intervention to the batched base.
    stored = l.rounded(state)
    if external:
        recovered = l.external(payload, centered=mode == "centered")
    else:
        recovered = l.read(stored, layout, mode)
    return stored, recovered


def replay(stack, site, moments, mode):
    before, edits = moments[:, 0], moments[:, 1:].flatten(0, 1)
    original = snapshot(stack, site, before, mode)
    corrected = snapshot(stack, site, edits, mode)
    undo = snapshot(stack, site, before, mode)
    redo = snapshot(stack, site, edits, mode)

    def restored(actual, repeat):
        return all(torch.equal(a, b) for a, b in zip(actual, repeat, strict=True))

    recovered = torch.cat(
        (original[1][:, None], corrected[1].reshape_as(moments[:, 1:])), dim=1
    )
    return recovered, restored(original, undo), restored(corrected, redo)


@torch.no_grad()
def audit(data):
    cases = [[row["original"], *row["edits"]] for row in data]
    if len(cases) != 32 or any(len(group) != 17 for group in cases):
        raise ValueError("expected 32 originals with 16 corrections each")
    moments = torch.tensor(
        [
            [[float(Fraction(v)) for v in item["m"]] for item in group]
            for group in cases
        ],
        dtype=k.DT,
    )
    truth = torch.tensor([[item["policy"] for item in group] for group in cases])
    centered = l.external(moments.flatten(0, 1), centered=True).reshape_as(moments)
    centered_policy = k.policy(centered.flatten(0, 1)).reshape_as(truth)
    scores = []
    for seed in l.SEEDS:
        stack = l.f.s.a.t.make(seed)
        for site in l.f.SITES:
            for mode in (*l.MODES, "centered"):
                recovered, undo, redo = replay(stack, site, moments, mode)
                scores.append(
                    {
                        "seed": seed,
                        "site": site,
                        "mode": mode,
                        "undo": undo,
                        "redo": redo,
                        "equal_centered": torch.equal(recovered, centered),
                        **measure(recovered, moments, truth, centered_policy),
                    }
                )
    return {
        "experiment": "LIME",
        "registration": "70f5e5c3e",
        "reference": measure(moments, moments, truth),
        "scores": scores,
    }


if __name__ == "__main__":
    l.f.s.a.t.setup()
    print(
        json.dumps(
            audit(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            allow_nan=False,
        )
    )
