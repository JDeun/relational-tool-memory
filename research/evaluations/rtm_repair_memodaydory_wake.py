"""WAKE: causal, selective toy Dory prefill vs exact direct expansion.

No checkpoint, semantic labels or prompts. MLP token counts omit routing,
projections and GDP work and do not measure runtime or peak memory.
"""

import json
from dataclasses import dataclass

import torch
from rtm_repair_memodaydory_model import Dory, parallel, recurrent

TOL = 1e-9
SEEDS = range(993301, 993309)


def fixture(seed, rows=8, length=16):
    """An independent small FP64 prefix, including distinct random layer weights."""
    rng = torch.Generator(device="cpu").manual_seed(seed)

    def rand(*shape):
        return 0.15 * torch.randn(*shape, dtype=torch.float64, generator=rng)

    cfg = {
        "model_type": "dory2",
        "hidden_size": 8,
        "hidden_act": "relu2",
        "intermediate_size": 13,
        "n_input_layers": 5,
        "n_recurrent_layers": 0,
        "n_output_layers": 0,
        "layer_types": ["linear_attention", "mlp"] * 2 + ["linear_attention"],
        "loop_input_mixing": True,
        "rms_norm_eps": 1e-5,
        "linear_num_householder": 3,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 3,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 2,
        "linear_conv_kernel_dim": 4,
    }
    w = {"model.embed_tokens.weight": rand(32, 8)}
    for j, kind in enumerate(cfg["layer_types"]):
        p = f"model.layers.{j}."
        w[p + "norm.weight"] = 1 + rand(8)
        p += "mixer."
        if kind == "mlp":
            w[p + "up_proj.weight"] = rand(13, 8)
            w[p + "down_proj.weight"] = rand(8, 13)
        else:
            for tag, size in zip("vkqabz", (24, 18, 6, 4, 12, 8), strict=True):
                w[p + tag + "_proj.weight"] = rand(size, 8)
            w[p + "conv1d.weight"] = rand(48, 1, 4)
            w[p + "A_log"] = rand(4)
            w[p + "dt_bias"] = rand(4)
            w[p + "norm.weight"] = 1 + rand(8)
            w[p + "out_proj.weight"] = rand(8, 8)
    ids = torch.randint(1, 32, (rows, length), generator=rng)
    return cfg, w, ids


@dataclass
class Trace:
    # [stage, row, token], [row, channel], [row, token, channel]
    masks: torch.Tensor
    read: torch.Tensor
    layer2: torch.Tensor


def direction(x):
    return x.new_tensor([1, -1] * 4) / 4


def prefix(net, ids, z):
    """The two paths share this one recurrent layer."""
    x = net.w["model.embed_tokens.weight"][ids]
    x[:, 0] += z * direction(x)
    return net.layer(x, 0)


def mlp(net, x, j, selective, packed):
    # No dependence on z except via the causal hidden states.
    if selective:
        mask = (x * direction(x)).sum(-1) > 0
    else:
        mask = torch.ones(x.shape[:2], dtype=torch.bool)
    out = x.clone()
    if packed:
        if mask.any():
            out[mask] = net.layer(x[mask][None], j)[0]
    else:
        for b in range(len(x)):
            for t in range(x.shape[1]):
                if mask[b, t]:
                    out[b, t] = net.layer(x[b : b + 1, t : t + 1], j)[0, 0]
    return out, mask


def route(net, h0, z, *, selective, packed):
    x, mask1 = mlp(net, h0, 1, selective, packed)
    x[:, 0] += z * direction(x)
    h2 = net.layer(x, 2)
    x, mask3 = mlp(net, h2, 3, selective, packed)
    y = net.layer(x, 4)[:, -1]
    return Trace(torch.stack((mask1, mask3)), y, h2)


def _max(x):
    if not torch.isfinite(x).all():
        raise ArithmeticError("Nonfinite trace")
    return x.abs().max().item()


def _diff(a, b):
    return {
        "maxLayer2Error": _max(a.layer2 - b.layer2),
        "maxReadError": _max(a.read - b.read),
        "maskDifferences": (a.masks != b.masks).sum(dim=(1, 2)).tolist(),
    }


def _identical(a, b):
    return (
        torch.equal(a.masks, b.masks)
        and torch.equal(a.read.view(torch.int64), b.read.view(torch.int64))
        and torch.equal(a.layer2.view(torch.int64), b.layer2.view(torch.int64))
    )


def _counts(x):
    return x.sum(dim=(1, 2)).tolist()


def _contrast(a, b):
    changes = a.masks != b.masks
    read = (a.read - b.read).abs()
    return {
        "firstMaskChanges": _counts(changes[:, :, :1]),
        "laterMaskChanges": _counts(changes[:, :, 1:]),
        "laterRowsChanged": changes[:, :, 1:].any(dim=2).sum(dim=1).tolist(),
        "readRowsChanged": int((read.amax(-1) > TOL).sum()),
        "maxReadDelta": _max(read),
    }


def _late(a, base, z):
    delta = a.read - base.read
    # For each output coordinate, the interval midpoint minimizes worst
    # absolute error across rows. This lower bound even allows an arbitrary
    # fixed vector for each seed and sign, but no input-dependent correction.
    return {
        "sameDirectionMaxError": _max(delta - z * direction(delta)),
        "bestConstantMaxError": _max(delta.amax(0) - delta.amin(0)) / 2,
    }


@torch.inference_mode()
def trial(seed, rows=8, length=16):
    cfg, w, ids = fixture(seed, rows, length)
    native = Dory(cfg, w, backend=recurrent)
    direct = Dory(cfg, w, backend=parallel)
    arms = {
        "base": (0, False),
        "branchOnly": (0, True),
        "plusFull": (1, False),
        "minusFull": (-1, False),
        "plus": (1, True),
        "minus": (-1, True),
    }
    table = {}
    audits = {}
    for name, (z, selective) in arms.items():
        h0 = prefix(native, ids, z)
        a = route(native, h0, z, selective=selective, packed=False)
        b = route(direct, h0, z, selective=selective, packed=True)
        table[name] = a
        audits[name] = {
            "countsByPosition": a.masks.sum(dim=1).tolist(),
            "mlpTokens": _counts(a.masks),
            "directMlpTokens": _counts(b.masks),
            **_diff(a, b),
        }

    # Re-run from ids, with no retention of mutated states across interventions.
    replay = {}
    for name in ("plus", "minus", "base", "branchOnly", "plus"):
        z, selective = arms[name]
        new = route(
            native, prefix(native, ids, z), z, selective=selective, packed=False
        )
        replay[name] = int(_identical(new, table[name]) and replay.get(name, True))

    return {
        "seed": seed,
        "arms": audits,
        "flip": _contrast(table["plus"], table["minus"]),
        "vsBranchOnly": {
            name: _contrast(table[name], table["branchOnly"])
            for name in ("plus", "minus")
        },
        "vsWriteOnly": {
            name: _contrast(table[name], table[name + "Full"])
            for name in ("plus", "minus")
        },
        "late": {
            name: _late(table[name], table["base"], arms[name][0])
            for name in ("plus", "minus")
        },
        "replay": replay,
    }


def _sum_pair(items):
    return [sum(stage) for stage in zip(*items, strict=True)]


def summarize(trials):
    audits = [a for t in trials for a in t["arms"].values()]
    live = [t["arms"][name] for t in trials for name in ("plus", "minus")]
    budget = 2 * sum(sum(t["arms"]["base"]["mlpTokens"]) for t in trials)
    read_error = max(a["maxReadError"] for a in audits)
    layer2_error = max(a["maxLayer2Error"] for a in audits)
    mask_errors = _sum_pair(a["maskDifferences"] for a in audits)
    equal = not any(mask_errors) and max(read_error, layer2_error) <= TOL
    late = [a for t in trials for a in t["late"].values()]
    changed = _sum_pair(t["flip"]["laterMaskChanges"] for t in trials)
    rows = sum(t["arms"]["base"]["countsByPosition"][0][0] for t in trials)
    return {
        "seeds": len(trials),
        "rows": rows,
        "signedRows": 2 * rows,
        "allArmMlpSlotsCompared": budget * 3,
        "signedMlpSlots": budget,
        "signedMlpTokens": _sum_pair(a["mlpTokens"] for a in live),
        "directSignedMlpTokens": _sum_pair(a["directMlpTokens"] for a in live),
        "signedMlpTokensSaved": budget - sum(sum(a["mlpTokens"]) for a in live),
        "laterSlotsPerStage": budget // 4 - rows,
        "flipLaterMaskChanges": changed,
        "flipFirstMaskChanges": _sum_pair(
            t["flip"]["firstMaskChanges"] for t in trials
        ),
        "flipReadRowsChanged": sum(t["flip"]["readRowsChanged"] for t in trials),
        "flipMaxReadDelta": max(t["flip"]["maxReadDelta"] for t in trials),
        "lateMaxError": max(a["sameDirectionMaxError"] for a in late),
        "bestConstantMaxError": max(a["bestConstantMaxError"] for a in late),
        "allReplayed": int(all(all(t["replay"].values()) for t in trials)),
        "maskDifferences": mask_errors,
        "maxReadError": read_error,
        "maxLayer2Error": layer2_error,
        "tolerance": TOL,
        "excludeAsDirectTie": int(equal),
    }


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    trials = [trial(seed) for seed in SEEDS]
    result = {"summary": summarize(trials), "bySeed": trials}
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
