"""MOTH. Charge the index when dropping one component of a normalized mixture."""

import json

import rtm_repair_memodaydory_dragonfly as a
import rtm_repair_memodaydory_gnat as g
import torch

DT = a.DT
RATES = torch.tensor([float(v) for v in g.RATES], dtype=DT)
TYPES = {"f32": torch.float32, "bf16": torch.bfloat16, "f16": torch.float16}
MODES = ("all", "last", "largest")


def observations(seed=1901101, n=96, steps=512):
    rng = torch.Generator().manual_seed(seed)

    def draw(*shape):
        return torch.rand(*shape, generator=rng, dtype=DT)

    rates = RATES[torch.arange(n) % len(RATES)]
    group = (2 * (draw(n, 1) < 0.5).to(DT) - 1) * (
        1 - 2 * (draw(n, steps) < rates[:, None]).to(DT)
    ).cumprod(1)
    return (
        group * 0.6 * (2 * (draw(n, steps) < 0.8).to(DT) - 1) * (draw(n, steps) < 0.625)
    )


def pack(flat, dtype, mode):
    if mode == "all":
        return flat.to(dtype), None
    if mode == "last":
        return flat[:, :7].to(dtype).contiguous(), None
    if mode != "largest":
        raise ValueError("storage mode")
    index = flat.argmax(1).to(torch.uint8)
    x = flat.clone()
    x[torch.arange(len(x)), index.long()] = flat[:, -1]
    return x[:, :7].to(dtype).contiguous(), index


def unpack(stored, index):
    x = stored.to(DT)
    if x.size(1) == 8:
        return x
    out = torch.cat((x, 1 - x.sum(1, keepdim=True)), 1)
    if index is not None:
        j = torch.arange(len(out))
        idx = index.long()
        out[:, 7], out[j, idx] = out[j, idx].clone(), out[:, 7].clone()
    return out


def normalize(x):
    total = x.sum(1, keepdim=True)
    return x / total


def label(x):
    mean = (x[:, ::2] - x[:, 1::2]).sum(1)
    return (mean > 1e-8).long() - (mean < -1e-8).long()


def trial(b, reference, dtype, mode):
    p = b.new_full((len(b), 8), 1 / 8)
    alive = torch.ones(len(p), dtype=torch.bool)
    invalid = negative = different = 0
    first = None
    max_tv = 0.0
    for i, z in enumerate(b.T):
        y = normalize(a.direct(p.reshape(-1, 4, 2), z, RATES).flatten(1))
        saved, idx = pack(y, dtype, mode)
        p = unpack(saved, idx)
        negative += int(((p < 0) & alive[:, None]).sum())
        ok = torch.isfinite(p).all(1) & (p >= 0).all(1) & (p.sum(1) > 0)
        alive &= ok
        if not alive.all() and first is None:
            first = i + 1
        invalid += int((~alive).sum())
        p[~alive] = 1 / 8
        p = normalize(p)
        ref = reference[:, i]
        tv = (p - ref).abs().sum(1) / 2
        max_tv = max(max_tv, float(tv.masked_fill(~alive, 0).max()))
        different += int(((label(p) != label(ref)) & alive).sum())
    return {
        "negative_cells_before_exclusion": negative,
        "first_invalid": first,
        "invalid_streams": int((~alive).sum()),
        "excluded_steps": invalid,
        "valid_steps": b.numel() - invalid,
        "max_valid_tv": max_tv,
        "valid_differences": different,
        "persistent_bytes": saved.element_size() * saved.size(1) + int(idx is not None),
        "pass": first is None and max_tv <= 1e-3 and different == 0,
    }


def study():
    b = observations()
    ref = a.reference(b, RATES)[:, 1:]
    w, s = ref.unbind(-1)
    pos = torch.stack(((w + s) / 2, (w - s) / 2), -1).flatten(2)
    return {
        k: {mode: trial(b, pos, v, mode) for mode in MODES} for k, v in TYPES.items()
    }


if __name__ == "__main__":
    a.setup()
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
