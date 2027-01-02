"""RUFF. Does an output-only correction reproduce a one-row intervention?

Layer 1 is pointwise, so its change is confined to the edited position p.
Adding that change to the original layer-2 output corrects the residual
but omits the change in the mixer. For a causal convolution of width K,
position p is outside the receptive field at distances >= K. Any remaining
difference there can still be carried by the recurrent state.

A row differs when any coordinate differs by more than TOL. All row
positions are zero-based. This measures hidden states, not task quality.
"""

import json
from collections import Counter

import torch
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_wake import fixture

TOL = 1e-9
SEEDS = range(3501001, 3501009)
POSITIONS = (1, 7, 14)
LENGTH = 16
ROWS = 8
ARMS = ("original", "addWrite", "addMlp")


def intervene(h0, p):
    if not 1 <= p < h0.size(1) - 1:
        raise ValueError("a predecessor and a later token are required")
    delta = h0[:, p - 1] - h0[:, p]
    rms = (delta.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    edited = h0.clone()
    edited[:, p] *= 1 + 0.5 * torch.tanh(delta / rms)
    return edited


def row_error(left, right):
    if left.shape != right.shape or left.ndim != 3:
        raise ValueError("paired sequences are required")
    dist = (left - right).abs().amax(-1)
    if not torch.isfinite(dist).all():
        raise ArithmeticError("nonfinite difference")
    return dist


def peak(errors):
    return errors.max().item() if errors.numel() else 0.0


def report(errors, p, width):
    """Compute whole, edited, later and out-of-window discrepancies."""
    changed = errors > TOL
    first = changed.long().argmax(1)
    starts = Counter(
        str(i) if any_change else "none"
        for i, any_change in zip(first.tolist(), changed.any(1).tolist(), strict=True)
    )

    def region(start):
        x = errors[:, start:]
        y = changed[:, start:]
        return {
            "available": x.numel(),
            "different": int(y.sum()),
            "sequences": int(y.any(1).sum()),
            "maxError": peak(x),
        }

    return {
        "first": dict(starts),
        "rowsByIndex": changed.sum(0).tolist(),
        "changedRows": int(changed.sum()),
        "matchingSequences": int((~changed.any(1)).sum()),
        "prefixChanged": int(changed[:, :p].sum()),
        "atWrite": int(changed[:, p].sum()),
        "atWriteMax": peak(errors[:, p]),
        "later": region(p + 1),
        "outsideWindow": region(p + width),
        "fartherThanWidth": region(p + width + 1),
        "last": int(changed[:, -1].sum()),
        "lastMax": peak(errors[:, -1]),
        "lastMin": errors[:, -1].min().item(),
        "maxError": peak(errors),
    }


def compare(net, h0, p):
    """Compare two local corrections to the full recomputation.

    addMlp grants a separate pass of layer 1 on exactly one token, even
    when the subsequent change is too small to affect the last token.
    """
    width = net.w["model.layers.2.mixer.conv1d.weight"].size(-1)
    if width != net.c["linear_conv_kernel_dim"] or width < 1:
        raise ValueError("invalid kernel width")
    edited = intervene(h0, p)
    h1 = net.layer(h0, 1)
    fresh1 = net.layer(edited, 1)
    h2 = net.layer(h1, 2)
    target = net.layer(fresh1, 2)
    row = net.layer(edited[:, p : p + 1], 1)
    raw = h2.clone()
    raw[:, p] += edited[:, p] - h0[:, p]
    mlp = h2.clone()
    mlp[:, p] += row[:, 0] - h1[:, p]
    estimates = {"original": h2, "addWrite": raw, "addMlp": mlp}
    changes0 = row_error(edited, h0)
    changes1 = row_error(fresh1, h1)
    # At a distance >= width, the token and all entries of its
    # convolution window derive from the identical pointwise suffix.
    same_suffix = torch.equal(h1[:, p + 1 :], fresh1[:, p + 1 :])
    if not same_suffix or not torch.equal(h1[:, :p], fresh1[:, :p]):
        raise ArithmeticError("layer 1 mixed positions")
    matches = {k: report(row_error(v, target), p, width) for k, v in estimates.items()}
    # The two correction paths intentionally keep the reference suffix.
    if not all(matches[k]["later"] == matches["original"]["later"] for k in ARMS):
        raise ArithmeticError("local correction altered later tokens")
    return {
        "position": p,
        "width": width,
        "sequences": len(h0),
        "tokens": h0.size(1),
        "writeChanged": int((changes0 > TOL).sum()),
        "mlpChanged": int((changes1 > TOL).sum()),
        "mlpReplayMax": peak(row_error(row, fresh1[:, p : p + 1])),
        "sameWindowInputs": same_suffix,
        **matches,
    }


def combine(reports):
    """Aggregate counts and maxima without treating copies as new inputs."""
    first = Counter()
    for x in reports:
        first.update(x["first"])
    total = {
        key: sum(r[key] for r in reports)
        for key in (
            "changedRows",
            "matchingSequences",
            "prefixChanged",
            "atWrite",
            "last",
        )
    }
    total.update(
        {
            key: max(r[key] for r in reports)
            for key in ("maxError", "atWriteMax", "lastMax")
        }
    )
    total.update(
        first=dict(first),
        lastMin=min(r["lastMin"] for r in reports),
        rowsByIndex=[
            sum(col) for col in zip(*(r["rowsByIndex"] for r in reports), strict=True)
        ],
    )
    for group in ("later", "outsideWindow", "fartherThanWidth"):
        d = {
            key: sum(r[group][key] for r in reports)
            for key in ("available", "different", "sequences")
        }
        d["maxError"] = max(r[group]["maxError"] for r in reports)
        total[group] = d
    return total


def summary(rows):
    return {
        "sequences": sum(r["sequences"] for r in rows),
        "totalRows": sum(r["sequences"] * r["tokens"] for r in rows),
        "writeChanged": sum(r["writeChanged"] for r in rows),
        "mlpChanged": sum(r["mlpChanged"] for r in rows),
        "mlpReplayMax": max(r["mlpReplayMax"] for r in rows),
        "sameWindowInputs": all(r["sameWindowInputs"] for r in rows),
        **{arm: combine([r[arm] for r in rows]) for arm in ARMS},
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    for seed in SEEDS:
        cfg, w, ids = fixture(seed, rows=ROWS, length=LENGTH)
        net = Dory(cfg, w, backend=recurrent)
        h0 = net.layer(w["model.embed_tokens.weight"][ids], 0)
        for p in POSITIONS:
            rows.append({"seed": seed, **compare(net, h0, p)})
    result = {
        "summary": summary(rows),
        "byPosition": {
            str(p): summary([r for r in rows if r["position"] == p]) for p in POSITIONS
        },
        "rows": rows,
        "tolerance": TOL,
        "uniqueInputs": len(SEEDS) * ROWS,
        "kernelWidth": rows[0]["width"],
        "note": "Full recomputation is the reference. Original measures its change from the unaltered layer-2 output. AddWrite and addMlp apply a single-row output correction. First is a histogram of the first mismatched row (none if matched). Positions are zero-based and reuse the same inputs. OutsideWindow starts at distance K, fartherThanWidth at K+1. Empty region maxima use 0 with available=0. Errors are maximum absolute coordinate differences. No semantic accuracy, time or peak memory is measured.",
    }
    print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
