"""MAYFLY. Separate recurrent arithmetic, storage rounding, and common rescaling."""

import json

import rtm_repair_memodaydory_dragonfly as a
import torch
from rtm_repair_memodaydory_slate import advance

DT = a.DT
TYPES = {"f64": DT, "f32": torch.float32, "bf16": torch.bfloat16, "f16": torch.float16}
STRIDE = (1, 16, 0)
PATHS = ("heads", "direct", "direct_scaled")


def vote(x):
    return (x > 1e-8).long() - (x < -1e-8).long()


def initial(b, mode):
    if mode == "heads":
        value = b.new_zeros(len(b), 4, 3, 2)
        value[:, :, 0, 0] = 0.25
        return value
    return b.new_full((len(b), 4, 2), 0.125)


def unpack(state, mode):
    if mode == "heads":
        return state[:, :, :2, 0]
    return a.moments(state)


def summarize(data, ref, valid, first):
    err = (data - ref).abs()
    sign = data[..., 1].sum(-1)
    truth = ref[..., 1].sum(-1)
    diff = (vote(sign) != vote(truth)) & valid
    bad = first[first > 0]
    wmax = float(err[..., 0][valid].max())
    smax = float((sign - truth).abs()[valid].max())
    return {
        "first_lost": int(bad.min()) if len(bad) else None,
        "lost_streams": len(bad),
        "ignored_after_loss": int((~valid).sum()),
        "valid_steps": int(valid.sum()),
        "max_weight": wmax,
        "max_mean": smax,
        "sign_changes": int(diff.sum()),
        "passes": bool(not len(bad) and max(wmax, smax) <= 1e-3 and not diff.any()),
    }


def track(b, ref, params, dtype, mode, stride):
    if mode not in PATHS:
        raise ValueError("unknown path")
    k, v, d, beta = params
    state = initial(b, mode)
    first = torch.zeros(len(b), dtype=torch.long)
    output = []
    validity = []
    for i, z in enumerate(b.T, 1):
        if mode == "heads":
            state = advance(state, d[:, i], beta[:, i], k[:, i], v[:, i])
        else:
            state = a.direct(state, z)
            if mode == "direct_scaled":
                state = state * (a.DECAY / (1 + z.abs()))[:, None, None]
        if stride and i % stride == 0:
            total = unpack(state, mode)[..., 0].sum(-1)
            state = state / total.reshape(-1, *([1] * (state.ndim - 1)))
        state = state.to(dtype).to(DT)
        raw = unpack(state, mode)
        total = raw[..., 0].sum(-1)
        good = (total > 0) & torch.isfinite(raw).all((1, 2))
        first[(first == 0) & ~good] = i
        valid = first == 0
        # Once evidence is lost we exclude the entire remaining suffix and
        # report it as failure. A safe placeholder only keeps tensors finite.
        state[~valid] = 0
        normalized = raw / torch.where(valid, total, 1.0)[:, None, None]
        normalized[~valid] = 0
        output.append(normalized)
        validity.append(valid)
    return summarize(torch.stack(output, 1), ref, torch.stack(validity, 1), first)


def audit():
    b = a.evidence(1896101, 64, 768, 0.5625)
    ref = a.reference(b)[:, 1:]
    k, v, d, beta = a.parameters(b)
    params = a.d.unit(k).repeat_interleave(2, -2), v, d, beta
    return {
        mode: {
            tag: {
                stride: track(b, ref, params, dtype, mode, stride) for stride in STRIDE
            }
            for tag, dtype in TYPES.items()
        }
        for mode in PATHS
    }


if __name__ == "__main__":
    a.setup()
    print(json.dumps(audit(), sort_keys=True, allow_nan=False))
