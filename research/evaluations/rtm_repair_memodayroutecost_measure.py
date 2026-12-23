"""R9061. Repeated single-thread CPU measurement of selection and application alone."""

import platform
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayreroute_data as source
from rtm_prefix_locks import PINS

REG = "03fa7accefb1aedd58aa95f07b1d7db2036b13d2"
NAMES = ("measure", "score", "verify")
ARMS = ("gatherInternal", "gatherLate", "packedInternal", "packedLate", "alwaysLate")
DESIGN = (2, 4, 5)


def file(n, label):
    if n not in range(9061, 9064) or NAMES[n - 9061] != label:
        raise ValueError("Bad measurement stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayroutecost-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9061]), PINS[n])


def schedule():
    return np.random.default_rng(906101).permuted(
        np.tile(np.arange(40), (15, 1)), axis=1
    )


def tensors():
    import torch

    obs, ep, raw, pol = [source.read(n) for n in (9055, 9056, 9057, 9058)]
    inputs = (
        raw["pairs"],
        raw["refs"],
        obs["origin"],
        ep["pools"],
        ep["address"][:2],
        raw["states"],
        raw["direct"],
    )
    return tuple(torch.from_numpy(v) for v in inputs), pol


def trial(args, setting):
    import torch
    from rtm_repair_memodayreroute_layer import Bank
    from torch.nn.functional import normalize

    phase, h, arm = setting
    pairs, refs, origin, pools, assignment, x, y = args
    k = source.WIDTHS[h]
    index = assignment[phase]
    internal = arm in (0, 2)
    packed = arm in (2, 3)

    def prepare():
        offset = -0.5 * refs.mean(1)
        if arm == 4:
            return (offset,)
        bank = Bank(pairs, refs, origin)
        out = bank.delta if internal else offset
        pool = pools[h, :, :k]
        if not packed:
            return origin, bank.unit, bank.valid, out, pool.clone()
        # One copy per bucket, with both languages aligned and the same tie order.
        ids, where = torch.unique(pool[::2], dim=0, sorted=True, return_inverse=True)
        ids = torch.stack([ids, ids + 1], dim=1)
        keys = bank.unit[ids].transpose(-2, -1).contiguous()
        allowed = bank.valid[ids]
        pos = (pool == torch.arange(64)[:, None]).long().argmax(-1)
        return origin, keys, allowed, out, ids, where, pos

    def run(state):
        chosen = []
        changes = []
        if arm in (0, 1):
            from types import SimpleNamespace

            origin, unit, valid, out, lookup = state
            bank = SimpleNamespace(origin=origin, unit=unit, valid=valid)
        elif packed:
            origin, keys, allowed, out, ids, where, pos = state
        for p in range(0, 64, 2):
            slot = index[p : p + 2]
            obs = x[p : p + 2]
            if packed:
                block = int(where[int(slot[0]) // 2])
                q = normalize(obs - origin[:, None], dim=-1)
                dots = torch.bmm(q, keys[block])
                mask = allowed[block]
                ix = pos[slot][:, None]
                sim = dots.gather(-1, ix[:, None].expand(-1, 4, -1)).squeeze(-1)
                accept = mask.gather(1, ix) & (sim >= 0.15)
                best, winner = dots.masked_fill(~mask[:, None], -torch.inf).max(-1)
                fallback = ids[block].gather(1, winner)
                retry = (best >= 0.15) & (best - sim >= 0.10)
                w = torch.where(accept, slot[:, None], torch.where(retry, fallback, -1))
            elif arm == 4:
                w = slot[:, None].expand(-1, 4)
            else:
                i = slot.repeat_interleave(4)
                _, found = Bank.route(bank, obs.reshape(8, -1), i, lookup[i])
                w = found.view(2, 4)
            chosen.append(w)
            if internal:
                answer = torch.where(
                    (w >= 0)[:, :, None], obs + out[w.clamp_min(0)], obs
                )
            elif arm == 4:
                answer = y[p : p + 2] + state[0][slot, None]
            else:
                answer = y[p : p + 2] + torch.where(w >= 0, out[w.clamp_min(0)], 0.0)
            changes.append(answer)
        return torch.cat(chosen), torch.cat(changes)

    return prepare, run


def reference(args, pol, setting):
    import torch

    phase, h, arm = setting
    pairs, _, origin, _, assignment, x, _ = args
    wanted = torch.from_numpy(pol["chosen"][phase, h])
    if arm == 4:
        wanted = assignment[phase, :, None].expand(-1, 4)
    if arm in (0, 2):
        center = pairs.double().mean(1) - origin[torch.arange(64) % 2]
        expected = x.double() - torch.where(
            (wanted >= 0)[:, :, None], 0.5 * center[wanted], 0.0
        )
    else:
        expected = torch.from_numpy(pol["scores"][phase, h, 7 if arm == 4 else 2])
    return wanted, expected


def measure():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args, pol = tensors()
    order = schedule()
    timings = np.zeros((15, 40, 2, 3), dtype=np.int64)
    size = np.zeros((15, 40), dtype=np.int64)
    checks = np.zeros((15, 40, 2))
    cases = list(np.ndindex(DESIGN))
    tasks = [trial(args, case) for case in cases]
    targets = [reference(args, pol, case) for case in cases]
    for prep, run in tasks:
        run(prep())
    for r, seq in enumerate(order):
        for j in seq:
            prep, run = tasks[j]
            w0, c0 = perf_counter_ns(), process_time_ns()
            state = prep()
            w1, c1 = perf_counter_ns(), process_time_ns()
            chosen, changes = run(state)
            w2, c2 = perf_counter_ns(), process_time_ns()
            timings[r, j] = [[w0, w1, w2], [c0, c1, c2]]
            size[r, j] = sum(z.numel() * z.element_size() for z in state)
            expected, output = targets[j]
            checks[r, j] = [
                (chosen != expected).sum().item(),
                (changes.double() - output).abs().max().item(),
            ]
            del state, chosen, changes
    before = np.array([z.element_size() * z.numel() for z in args[:3]])
    return {
        "order": order,
        "ticks": timings,
        "size": size,
        "checks": checks,
        "before": before,
    }


def main():
    import torch

    with torch.inference_mode():
        raw = measure()
    io.save(
        file(9061, "measure"),
        {
            "run": 9061,
            "registration": REG,
            "sources": [PINS[n] for n in (9055, 9056, 9057, 9058)],
            "arms": ARMS,
            "seed": 906101,
            "torch": str(torch.__version__),
            "platform": platform.machine(),
            "layout": "15 repetitions over 2 phases x 4 widths x 5 implementation paths. Wall and process CPU ticks in ns at preparation start, first query start and last output. Addressing, selection and correction only. Retained tensor bytes; common raw examples, reference scores and origin also tabulated separately.",
        },
        raw,
    )


if __name__ == "__main__":
    main()
