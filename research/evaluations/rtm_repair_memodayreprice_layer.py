"""Synchronized GPU cost on an unchanged panel while trust evolves."""

import numpy as np
import rtm_repair_memodayreprice_data as m
import torch
from rtm_repair_memodaycausesplit_layer import delta
from rtm_repair_memodaycausewrite_core import parts
from rtm_repair_memodayfocusgpu_measure import exclusive
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaytailpair_layer import timed
from rtm_repair_memodaytrustscale_layer import response
from rtm_repair_memodaywriter_core import apply_ffn, coefficients, predict


def build(block, gemma, x, z, head, banks, arm, levels, mask):
    """Compute all 27 scores with one projection of each bank's features."""
    s = levels[:, None, None]
    signed = s * mask
    active = (s != 0).float()
    key = "avgX" if arm == 1 else "avgZ"
    pair = z if arm == 2 else x
    scale = head["avgZ_sd"] if arm == 2 else head["avgX_sd"]
    moves = []
    for weights in banks:
        odd, even = parts(x, head, weights[arm])
        moves.append(delta(pair, odd, even, signed, active, scale))
    move = torch.cat(moves, dim=0)
    if arm == 0:
        state = apply_ffn(block, gemma, x[:, None] + move).mean(0)
    else:
        state = pair.mean(0) + move
    return predict(state, head, key)


def copy_row(table, index):
    return table[index].clone()


def capture(net, gemma):
    i = int(gemma)
    block = net.model.language_model.layers[16]
    policy = m.read(9673)
    previous = m.prev.read(9660 + i)
    x, z, mask = (
        torch.from_numpy(v).cuda()
        for v in (previous["x"][0], previous["z"][0], previous["prob"][0] >= 0.5)
    )
    del previous
    head = coefficients(heads(m.prev.prev.prev.previous.pair.read(9486), i), "cuda")
    params = m.prev.prev.prev.read(9620 + i)
    banks = [
        [[torch.from_numpy(params[k][b, j]).cuda() for k in "ABCVU"] for j in range(3)]
        for b in range(3)
    ]
    levels = torch.arange(-4.0, 5.0, device="cuda") / 2
    prepared = [(block, gemma, x[:, ctx], z[:, ctx], head) for ctx in range(16)]
    gates = [mask[ctx, :, None] for ctx in range(16)]
    for arm in range(3):
        warm = build(*prepared[0], banks, arm, levels, gates[0])
        response(*prepared[0], banks[1], arm, levels[6], gates[0])
        copy_row(warm, 15)
        del warm
    torch.cuda.synchronize()
    builds = np.empty((5, 16, 3, 3), np.int64)
    costs = np.empty((5, 4, 32, 6, 3), np.int64)
    tables = np.empty((5, 16, 3, 27, 16), np.float32)
    scores = np.empty((5, 4, 32, 6, 16), np.float32)
    retained = []
    for r in range(5):
        exclusive()
        store = {}
        for ctx in range(16):
            for a in policy["buildOrder"][r, ctx].tolist():
                table, builds[r, ctx, a] = timed(
                    build, *prepared[ctx], banks, a, levels, gates[ctx]
                )
                store[ctx, a] = table
                del table
        retained.append(sum(t.element_size() * t.nelement() for t in store.values()))
        observed = {}
        for phase, site in np.ndindex(4, 32):
            ctx = site % 16
            ix = int(policy["steps"][phase, site])
            b, k = divmod(ix, 9)
            for a in policy["order"][r, phase, site].tolist():
                if a < 3:
                    result, elapsed = timed(
                        response, *prepared[ctx], banks[b], a, levels[k], gates[ctx]
                    )
                else:
                    result, elapsed = timed(copy_row, store[ctx, a - 3], ix)
                costs[r, phase, site, a] = elapsed
                observed[phase, site, a] = result
                del result
        for loc, v in observed.items():
            scores[(r, *loc)] = v.cpu().numpy()
        for loc, v in store.items():
            tables[(r, *loc)] = v.cpu().numpy()
        del v, observed, store
        print("Repeat", r + 1, flush=True)
    return {
        "build": builds,
        "ns": costs,
        "scores": scores,
        "table": tables,
        "retained": np.array(retained),
        "inputBytes": np.asarray(
            sum(t.element_size() * t.nelement() for t in (x, z, mask))
        ),
        **policy,
    }
