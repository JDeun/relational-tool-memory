"""Share the adapter products and issue both FFN directions together."""

import numpy as np
import rtm_repair_memodaycausewrite_data as old
import rtm_repair_memodayoddbatch_data as m
import torch
from rtm_repair_memodaycausewrite_core import parts
from rtm_repair_memodayconfirmradius_layer import both
from rtm_repair_memodayfocusgpu_measure import exclusive
from rtm_repair_memodayhinge_geometry import decide
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaytailpair_layer import timed
from rtm_repair_memodaywriter_core import apply_ffn, center, coefficients, predict


def packed(block, gemma, x, z, head, bank, arm, s, active, mask):
    if arm not in range(4):
        raise ValueError("Expected one of the four learned paths")
    if not active:
        return decide(block, gemma, x, z, head, bank, arm, s, False, mask)
    odd, even = parts(x, head, bank[(0, 0, 1, 2)[arm]])
    pair = z if arm == 3 else x
    key = "avgX" if arm == 2 else "avgZ"
    mid, diff = center(pair)
    sd = head["avgZ_sd" if arm == 3 else "avgX_sd"]
    signed = (s * mask) * (diff + sd * odd)
    common = sd * even
    moves = torch.stack((signed + common, -signed + common))
    if arm == 1:
        state = apply_ffn(block, gemma, x[None] + moves[:, None]).mean(1)
    elif arm == 0:
        state = apply_ffn(block, gemma, mid + moves)
    else:
        state = mid + moves
    selected, other = predict(state, head, key).unbind(0)
    return torch.where(mask[:, 0], (selected - other) * 0.5, selected)


def capture(net, gemma):
    i = int(gemma)
    block = net.model.language_model.layers[16]
    policy = m.read(9726)
    previous = m.prev.read(9719 + i)
    x, z, mask = (
        torch.from_numpy(v).cuda()
        for v in (previous["x"][0], previous["z"][0], previous["prob"][0] >= 0.5)
    )
    del previous
    head = coefficients(heads(old.previous.pair.read(9486), i), "cuda")
    params = old.read(9620 + i)
    banks = [
        [[torch.from_numpy(params[k][b, j]).cuda() for k in "ABCVU"] for j in range(3)]
        for b in range(3)
    ]
    levels = torch.arange(-1.0, 2.0, device="cuda") * 2
    prepared = [(block, gemma, x[:, j], z[:, j], head) for j in range(16)]
    ns = np.empty((5, 4, 32, 8, 3), np.int64)
    scores = np.empty((5, 4, 32, 8, 16), np.float32)
    calls = (both, packed)
    for j, arm in np.ndindex(2, 4):
        calls[j](*prepared[0], banks[0], arm, levels[2], True, mask[0, :, None])
    for r in range(5):
        exclusive()
        values = {}
        for phase, site in np.ndindex(4, 32):
            ctx = site % 16
            b, d = divmod(int(policy["steps"][phase, site]), 3)
            s = levels[d]
            gate = mask[ctx, :, None]
            for a in policy["order"][r, phase, site].tolist():
                j, arm = divmod(a, 4)
                key = (r, phase, site, a)
                values[key], ns[key] = timed(
                    calls[j], *prepared[ctx], banks[b], arm, s, d != 1, gate
                )
        for key, v in values.items():
            scores[key] = v.cpu().numpy()
        del values, v
        print("Repeat", r + 1, flush=True)
    return {**policy, "ns": ns, "scores": scores}
