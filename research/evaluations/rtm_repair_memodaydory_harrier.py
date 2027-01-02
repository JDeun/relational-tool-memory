"""HARRIER. Freeze a lag-three sign decoder, truncate suffix transformations."""

import json
from collections import Counter, deque

import rtm_repair_memodaydory_kestrel as a
import torch

g = a.g
slate = a.k.g.s
SEEDS = range(1859101, 1859107)
LAGS = (6, 12, 18, 24)
COPIES = 12
PRECISIONS = {"FP64": torch.float64, "FP32": torch.float32}
CUTS = {"full": 0.0, **{str(n): 2.0**-n for n in (40, 24, 16, 8)}}


def update(m, b, decay, beta, key, value):
    # Three identity columns receive the homogeneous part of the same
    # sequential affine updates. Only B receives the actual value vectors.
    return (
        slate.advance(m, decay, beta, key, torch.zeros_like(key)),
        slate.advance(b, decay, beta, key, value),
    )


def maps(net, suffix, lags):
    """Only suffix ids enter here, without signal tokens or earlier caches."""
    if min(lags) < 4 or suffix.shape[1] < max(lags):
        raise ValueError("need suffix covering all lags beyond three")
    table = net.w["model.embed_tokens.weight"]
    window = deque(maxlen=4)
    for lag, ids in enumerate(suffix.T, 1):
        _, packed, decay, beta = slate.cache._project(net, table[ids])
        window.append(packed)
        if lag <= 3:
            continue
        inputs = torch.stack(tuple(window), 1).transpose(1, 2)
        value, key, _ = slate.cache._parts(net, inputs)
        if lag == 4:
            n, _, h, d = key.shape
            m = torch.eye(d, dtype=key.dtype).expand(n, h, d, d)
            b = key.new_zeros((n, h, d, value.size(-1)))
        m, b = update(m, b, decay, beta, key, value)
        if lag in lags:
            yield lag, m, b


def inverse(svd, residual, cutoff):
    u, s, vh = svd
    keep = s > cutoff
    safe = torch.where(keep, s, torch.ones_like(s))
    right = (u.transpose(-2, -1) @ residual) * (keep / safe)[..., None]
    return vh.transpose(-2, -1) @ right, keep.sum(-1)


def choose(rows):
    return max(rows, key=lambda key: (rows[key]["hits"], rows[key]["both"], CUTS[key]))


def paired(x):
    return x.reshape(len(x) // 2, 2, -1)


def score(x, head):
    return (x.flatten(1) @ head[0] + head[1]).reshape(-1, 2)


def measure(estimate, rank, head, reference):
    # Only single-row observations enter the frozen linear predictor.
    output = score(estimate, head)
    baseline = score(reference, head)
    if not bool(torch.isfinite(output).all() and torch.isfinite(estimate).all()):
        raise ArithmeticError("nonfinite reconstruction")
    agree = (output < 0) == (baseline < 0)
    correct = (output < 0) == torch.tensor([True, False])
    error = (estimate - reference).abs().flatten(1).amax(-1)
    return {
        "rows": output.numel(),
        "pairs": len(output),
        "hits": int(correct.sum()),
        "both": int(correct.all(-1).sum()),
        "negative_hits": int(correct[:, 0].sum()),
        "positive_hits": int(correct[:, 1].sum()),
        "agree": int(agree.sum()),
        "both_agree": int(agree.all(-1).sum()),
        "ties": int((output == 0).sum()),
        "rank_hist": torch.bincount(rank.flatten(), minlength=4).tolist(),
        "mean_rank": float(rank.double().mean()),
        "max_abs": float(error.max()),
        "mean_row_max_abs": float(error.mean()),
        "above_1e_10": int((error > 1e-10).sum()),
    }


def study(stack, prefixes, seed, frozen=None):
    words = a.tokens(
        prefixes, seed, copies=COPIES, length=max(LAGS), alphabet=tuple(range(13))
    )
    steps = a.stream(stack, words, (3, *LAGS))
    lag, initial = next(steps)
    if lag != 3 or initial.state.shape[1:] != (4, 3, 2):
        raise ArithmeticError("unexpected geometry")
    ref = initial.state
    head = g.fit(paired(ref)) if frozen is None else frozen
    transforms = maps(stack.nets[0], words[:, 2:].clone(), LAGS)
    data = {}
    for (lag, cache), (index, m, b) in zip(steps, transforms, strict=True):
        if lag != index:
            raise ArithmeticError("lag mismatch")
        # Factor the same M once across the two storage formats.
        svd = torch.linalg.svd(m, full_matrices=False)
        formats = {}
        for name, dtype in PRECISIONS.items():
            current = cache.state.to(dtype).double()
            residual = current - b
            rows = {}
            for label, cutoff in CUTS.items():
                estimate, rank = inverse(svd, residual, cutoff)
                rows[label] = measure(estimate, rank, head, ref)
            formats[name] = rows
        # Diagnostic only, after scoring. No reference was used for the inverse.
        data[str(lag)] = {
            "forward_max_abs": float((m @ ref + b - cache.state).abs().max()),
            "singular_min": float(svd.S.min()),
            "singular_max": float(svd.S.max()),
            "formats": formats,
        }
    return head, {"reference": g.measure(paired(ref), head), "lags": data}


@torch.no_grad()
def audit(seed):
    stack = a.k.t.make(seed)
    head, train = study(stack, g.TRAIN, seed + 300)
    selected = {
        lag: {fmt: choose(rows) for fmt, rows in frame["formats"].items()}
        for lag, frame in train["lags"].items()
    }
    _, test = study(stack, g.TEST, seed + 400, head)
    return {"seed": seed, "selected": selected, "train": train, "test": test}


def combine(rows):
    out = {}
    for key in rows[0]:
        values = [r[key] for r in rows]
        if key == "rank_hist":
            out[key] = [sum(col) for col in zip(*values, strict=True)]
        elif key == "max_abs":
            out[key] = max(values)
        elif key.startswith("mean_"):
            out[key] = sum(
                v * r["rows"] for v, r in zip(values, rows, strict=True)
            ) / sum(r["rows"] for r in rows)
        else:
            out[key] = sum(values)
    return out


def summary(cases, lag, fmt):
    records = [row["test"]["lags"][lag]["formats"][fmt] for row in cases]
    choices = [row["selected"][lag][fmt] for row in cases]
    selected = [r[c] for r, c in zip(records, choices, strict=True)]
    diffs = [
        s["hits"] - r["full"]["hits"] for s, r in zip(selected, records, strict=True)
    ]
    return {
        "selected": combine(selected),
        "choices": dict(Counter(choices)),
        "selected_minus_full": sum(diffs),
        "wins": sum(d > 0 for d in diffs),
        "losses": sum(d < 0 for d in diffs),
        **{key: combine([r[key] for r in records]) for key in CUTS},
    }


def main():
    cases = [audit(s) for s in SEEDS]
    return {
        "cases": cases,
        "summary": {
            str(lag): {fmt: summary(cases, str(lag), fmt) for fmt in PRECISIONS}
            for lag in LAGS
        },
        "reference": g.combine([row["test"]["reference"] for row in cases]),
        "cutoffs": CUTS,
        "work_per_row": {
            str(lag): {
                "suffix_tokens": lag,
                "projections": lag,
                "windows": lag - 3,
                "updates_per_head_per_matrix": 3 * (lag - 3),
                "M_elements": 36,
                "B_elements": 24,
                "SVD_elements": 84,
                "SVD_3x3": 4,
            }
            for lag in LAGS
        },
        "scope": "Per-lag costs from scratch, excluding scratch storage. This sweep shares the suffix stream across lags and each decomposition across formats and thresholds. Matrices and inverse arithmetic use FP64. Only final observations are rounded. Rank is per head. Thresholds are selected per network, lag and format on training accuracy then joint hits then larger cutoff.",
    }


if __name__ == "__main__":
    a.k.t.setup()
    print(json.dumps(main(), sort_keys=True, allow_nan=False))
