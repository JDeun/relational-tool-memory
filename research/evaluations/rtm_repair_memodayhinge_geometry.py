"""Geometry of a symmetric write about a common feature midpoint."""

import numpy as np
import torch
from rtm_repair_memodaycausesplit_layer import delta, write
from rtm_repair_memodaycausewrite_core import parts
from rtm_repair_memodayfocusgpu_measure import exclusive
from rtm_repair_memodaytailpair_layer import timed
from rtm_repair_memodaytrustscale_layer import response
from rtm_repair_memodaywriter_core import apply_ffn, center, predict


def amount(x, head, weights, s, mask):
    odd, even = parts(x, head, weights[0])
    return delta(x, odd, even, s * mask, (s != 0).float(), head["avgX_sd"])


def shift(x, move, radius, active):
    step = (radius - 1) * active * center(x)[1]
    return torch.stack((move + step, move - step))


def score(block, gemma, x, z, head, move, radius, active):
    if not active:
        return predict(z.mean(0), head, "avgZ")
    if radius == 0:
        state = apply_ffn(block, gemma, x.mean(0) + move)
    else:
        state = apply_ffn(block, gemma, x + shift(x, move, radius, True)).mean(0)
    return predict(state, head, "avgZ")


def sample(net, block, through, gemma, main, ctx, head, banks, levels, raw, radii):
    ids, pos = main
    before, zfull = through(net, ids)[-2:]
    x, z = before[pos], zfull[pos]
    for state, k in ((x, "x"), (z, "z")):
        np.testing.assert_array_equal(state.cpu().numpy(), raw[k])
    mask = torch.as_tensor(raw["prob"] >= 0.5, device=x.device)[:, None]
    values = []
    for weights in banks:
        moves = [amount(x, head, weights, s, mask) for s in levels]
        values.append(
            torch.stack(
                [
                    torch.stack(
                        [
                            score(block, gemma, x, z, head, v, r, k != 4)
                            for k, v in enumerate(moves)
                        ]
                    )
                    for r in radii
                ]
            )
        )
    midpoint = predict(apply_ffn(block, gemma, x.mean(0)), head, "avgZ")
    b = ctx % 3
    rows, changes, errors = [], [], []
    for j, radius in enumerate(radii):
        k = (ctx + 3 * b + j) % 9
        move = amount(x, head, banks[b], levels[k], mask)
        change = shift(x, move, radius, k != 4)
        with write(block, gemma, pos, change):
            actual = through(net, ids)[-1]
        target = actual[pos]
        rows.append(target.mean(0))
        changes.append(change)
        diff = (actual - zfull).abs()
        neutral = diff.max() if k == 4 else diff.new_zeros(())
        diff[pos] = 0
        errors.append(
            torch.stack(
                (
                    (target - apply_ffn(block, gemma, x + change)).abs().max(),
                    diff.max(),
                    neutral,
                )
            )
        )
    moved = torch.stack(rows)
    results = {
        "grid": torch.stack(values, dim=1),
        "midpoint": midpoint,
        "live": predict(moved, head, "avgZ"),
        "moved": moved,
        "shift": torch.stack(changes),
        "errors": torch.stack(errors),
    }
    return {k: v.cpu().numpy() for k, v in results.items()}


def merge(groups):
    positions = {"grid": 3, "shift": 2, "midpoint": 0}
    return {
        "rad_" + k: np.stack([v[k] for v in groups], axis=positions.get(k, 1))
        for k in groups[0]
    }


def decide(block, gemma, x, z, head, bank, arm, s, active, mask):
    if not active and arm < 2:
        return predict(z.mean(0), head, "avgZ")
    if arm >= 2:
        return response(block, gemma, x, z, head, bank, arm - 1, s, mask)
    if arm == 1:
        return response(block, gemma, x, z, head, bank, 0, s, mask)
    move = amount(x, head, bank, s, mask)
    return score(block, gemma, x, z, head, move, 0.0, True)


def benchmark(
    block, gemma, head, banks, levels, raw, policy, *, pair_banks=None, reader=decide
):
    x, z, mask = (
        torch.as_tensor(v, device=levels.device)
        for v in (raw["x"][0], raw["z"][0], raw["prob"][0] >= 0.5)
    )
    pre = [(block, gemma, x[:, j], z[:, j], head) for j in range(16)]
    steps = policy["steps"]
    ns = np.empty((5, 4, 32, 7, 3), np.int64)
    scores = np.empty((5, 4, 32, 7, 16), np.float32)

    def choose(arm, b):
        return (pair_banks if arm == 1 and pair_banks is not None else banks)[b]

    for arm in range(7):
        reader(*pre[0], choose(arm, 0), arm, levels[8], True, mask[0, :, None])
    for rep in range(5):
        exclusive()
        results = {}
        for phase, site in np.ndindex(4, 32):
            ctx = site % 16
            b, d = divmod(int(steps[phase, site]), 3)
            s = levels[4 * d]
            gate = mask[ctx, :, None]
            for a in policy["order"][rep, phase, site].tolist():
                values, ns[rep, phase, site, a] = timed(
                    reader, *pre[ctx], choose(a, b), a, s, d != 1, gate
                )
                results[phase, site, a] = values
                del values
        for key, v in results.items():
            scores[(rep, *key)] = v.cpu().numpy()
        del v, results
        print("Repeat", rep + 1, flush=True)
    return {"scores": scores, "ns": ns, "steps": steps, "order": policy["order"]}
