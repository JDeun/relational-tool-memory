"""WINCH. Two direct readouts immediately after a residual MLP.

The sign-only path folds a trained linear head into the down projection.
The pooled path retains down weights and reconstructs normalized scores.
Neither identity applies to layer 4 or later. No runtime measurements.
"""

import json

import torch
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_wake import fixture

ROOT = "model.layers.3."
SEEDS = range(994701, 994709)
LENGTHS = (8, 16, 32, 64)
TOL = 1e-9


def install(down, w):
    """Two projected vectors only. This operation needs the down matrix."""
    u, v = w.chunk(2)
    return down.T @ u, down.T @ v


def direct(h, x, up, banks, w, folded):
    """Return both unnormalized numerators. No down weights are passed in.

    h is the retained residual and x the layer-normalized MLP input.
    Both bank paths reuse the entire residual and the final up activation.
    """
    n = h.shape[1]
    if n < 1:
        raise ValueError("At least one token is required")
    u, v = w.chunk(2)
    du, dv = folded
    last = torch.relu(x[:, -1] @ up.T).square()
    shared = h.mean(1) @ u + h[:, -1] @ v + last @ (du / n + dv)
    if n == 1:
        return shared.expand(len(banks), -1)
    values = []
    for bank in banks:
        active = torch.relu(x[:, :-1] @ up[bank].T).square()
        values.append(shared + (active.mean(1) @ du[bank]) * ((n - 1) / n))
    return torch.stack(values)


def pooled(h, x, up, down, banks, w):
    """Aggregate selected channels after the nonlinearity and before down.

    Only the final token needs the full down projection. Each preceding
    bank contributes one sum projected by its own selected down columns.
    """
    n = h.shape[1]
    if n < 1:
        raise ValueError("At least one token is required")
    final_delta = torch.relu(x[:, -1] @ up.T).square() @ down.T
    final = h[:, -1] + final_delta
    residual = h.mean(1)
    rows = []
    for bank in banks:
        delta = final_delta
        if n > 1:
            active = torch.relu(x[:, :-1] @ up[bank].T).square()
            delta = delta + active.sum(1) @ down[:, bank].T
        mean = residual + delta / n
        rows.append(torch.cat((mean, final), dim=-1))
    vectors = torch.stack(rows)
    lengths = vectors.norm(dim=-1, keepdim=True)
    return (vectors / torch.where(lengths > 0, lengths, 1.0)) @ w


def _audit(reference, candidate, label):
    """Use the full path to define the absolute near-zero region."""
    error = float((reference - candidate).abs().max())
    boundary = reference.abs() <= TOL
    mismatch = reference.sign() != candidate.sign()
    outside = int((mismatch & ~boundary).sum())
    if error > TOL or outside:
        raise ArithmeticError("Pooled layer 3 " + label + " disagreement")
    return {
        "maxPooled" + label + "Error": error,
        "pooled" + label + "Boundary": int(boundary.sum()),
        "pooled" + label + "BoundaryMismatches": int((boundary & mismatch).sum()),
        "pooled" + label + "OutsideMismatches": outside,
        "pooled" + label + "SignMismatches": int(mismatch.sum()),
    }


def full(h, x, up, down, banks, w):
    """Materialize residuals, full down projection, concatenation and norm."""
    z = torch.relu(x @ up.T).square()
    features = []
    for bank in banks:
        keep = torch.zeros_like(z)
        keep[:, :-1, bank] = z[:, :-1, bank]
        keep[:, -1] = z[:, -1]
        y = h + keep @ down.T
        features.append(torch.cat((y.mean(1), y[:, -1]), dim=-1))
    vectors = torch.stack(features)
    norm = vectors.norm(dim=-1)
    # A zero feature has score zero by convention.
    unit = vectors / torch.where(norm > 0, norm, 1.0)[..., None]
    return vectors @ w, unit @ w, norm


def compare(h, x, up, down, banks, w):
    raw, score, norm = full(h, x, up, down, banks, w)
    folded = direct(h, x, up, banks, w, install(down, w))
    normalized = pooled(h, x, up, down, banks, w)
    if not all(torch.isfinite(t).all() for t in (raw, score, norm, folded, normalized)):
        raise ArithmeticError("Nonfinite readout")
    err = float((raw - folded).abs().max())
    disagreements = int((folded.sign() != score.sign()).sum())
    if err > TOL or disagreements:
        raise ArithmeticError("Folded layer 3 sign check failed")
    # Use full numerators for this separate test to isolate the effect of
    # normalization from roundoff due to changing the order of operations.
    contrast = (score[0] - score[1]) / 2
    pre = (raw[0] - raw[1]) / 2
    mismatch = contrast.sign() != pre.sign()
    return {
        **_audit(score, normalized, "Score"),
        **_audit(contrast, (normalized[0] - normalized[1]) / 2, "Contrast"),
        "rows": len(h),
        "signedReadouts": score.numel(),
        "maxNumeratorError": err,
        "signMismatches": disagreements,
        "zeroScores": int((score == 0).sum()),
        "zeroNorms": int((norm == 0).sum()),
        "distinctNorms": int((norm[0] != norm[1]).sum()),
        "contrastSignMismatches": int(mismatch.sum()),
        "contrastStrictReversals": int((contrast.sign() * pre.sign() < 0).sum()),
        "contrastTies": int(((contrast == 0) | (pre == 0)).sum()),
    }


@torch.inference_mode()
def trial(seed, length):
    cfg, weights, ids = fixture(seed, rows=8, length=length)
    net = Dory(cfg, weights, backend=recurrent)
    h = weights["model.embed_tokens.weight"][ids]
    for layer in range(3):
        h = net.layer(h, layer)
    # Drop both heading tokens only after the full contextual prefix.
    h = h[:, 2:]
    x = net.norm(h) * weights[ROOT + "norm.weight"]
    up = weights[ROOT + "mixer.up_proj.weight"]
    down = weights[ROOT + "mixer.down_proj.weight"]
    generator = torch.Generator(device="cpu").manual_seed(seed + 10000 * length)
    w = torch.randn(16, dtype=torch.float64, generator=generator)
    banks = (torch.arange(4), torch.arange(9, 13))
    return compare(h, x, up, down, banks, w)


def projection_budget(d, intermediate, bank, retained):
    """FP32 weights. MAC estimates cover only up/down projections and setup."""
    matrix = d * intermediate
    block = d * bank
    return {
        "width": d,
        "intermediate": intermediate,
        "bank": bank,
        "bytes": {
            "down": 4 * matrix,
            "installedVectors": 2 * 4 * intermediate,
            "oneBankUp": 4 * block,
            "oneBankDown": 4 * block,
            "oneBankUpAndDown": 8 * block,
        },
        "installationMAC": 2 * matrix,
        "projectionMACByRetainedTokens": {
            str(n): {
                "full": 2 * n * matrix,
                "oneBank": 2 * (matrix + (n - 1) * block),
                "twoBanksSharedLast": 2 * (matrix + 2 * (n - 1) * block),
                "directTwoBanks": matrix + 2 * (n - 1) * block,
                "pooledTwoBanks": 2 * matrix
                + 2 * (n - 1) * block
                + (2 * block if n > 1 else 0),
            }
            for n in retained
        },
    }


def _pool(rows):
    return {
        name: (max if name.startswith("max") else sum)(row[name] for row in rows)
        for name in rows[0]
    }


def report():
    rows = {
        str(seed): {str(length): trial(seed, length) for length in LENGTHS}
        for seed in SEEDS
    }
    lengths = {
        str(length): _pool([r[str(length)] for r in rows.values()])
        for length in LENGTHS
    }
    return {
        "bySeed": rows,
        "byInputLength": lengths,
        "total": _pool(list(lengths.values())),
        "tolerance": TOL,
        "fp32": projection_budget(3072, 12288, 128, (8, 16, 32, 64)),
        "scope": {
            "layer": 3,
            "pooledRequiresFullDown": True,
            "boundaryRule": "absolute full score or half-difference <= tolerance",
            "numeratorDeterminesNormalizedScoreInGeneral": False,
            "extendsToLaterLayers": False,
            "includesDotProductsNormsOrOtherRuntimeCosts": False,
            "measured": False,
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
