"""R8780–81. Capture one final post-normalization state per independent order."""

import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rtm_repair_memodaybranch_text as delivery
import rtm_repair_memodayonestate_data as data
import rtm_repair_memodaytransfer_text as locker
import torch
from rtm_prefix_cache import tensors
from rtm_repair_memodaybranch_live import prefill, prefills
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybytes_meter import _energy, _gpu
from rtm_repair_memodaypair_run import clock
from rtm_repair_memodayserve_run import fork


def collect_rows(tail, cache, lines, arms, device, repeat=False):
    width = len(lines)
    ids = torch.tensor(lines * arms, device=device)
    saved = []

    def record(module, args):
        if args[0].shape != (arms * width, 1, tail.width):
            raise ValueError("Unexpected head input")
        saved.append(args[0][:, -1].detach().clone())

    def forward():
        branch = fork(cache, width)
        result = tail.net(
            input_ids=ids, past_key_values=branch, use_cache=True, logits_to_keep=1
        )
        if (
            result.past_key_values.get_seq_length()
            != cache.get_seq_length() + ids.shape[-1]
        ):
            raise ValueError("Incorrect suffix length")
        return result.logits[:, -1].index_select(1, tail.ids)

    tail._guard()
    with tail.head.register_forward_pre_hook(record):
        digits = forward()
    tail._guard()
    if len(saved) != 1:
        raise ValueError("Expected exactly one final state per row")
    if repeat and not torch.equal(digits, forward()):
        raise ValueError("Hook perturbed native scores")
    h = saved[0]
    projected = tail.project(h)
    error = (projected.float() - digits.float()).abs().max().item()

    def panel(x):
        return x.float().reshape(arms, width, -1).cpu().numpy()

    return panel(h), panel(digits), error, ids.numel()


def measure(tail, tok, i, bit, pairs, device, training):
    prompts = delivery if training else locker
    arms = 5 if training else 7
    lines, writes, dest = prefills(tok, i, bit, tuple(range(arms)), prompts)
    ids = torch.tensor(lines, device=device)
    cache = prefill(tail.net, ids, writes, dest)
    values = tensors(cache)
    audit = {k: t._version for k, t in values.items()}
    # Four independent groups of four training offers per policy.
    suffix = [prompts.suffix(tok, i, j % 4, pair) for j, pair in enumerate(pairs)]
    h, s, error, n = collect_rows(tail, cache, suffix, arms, device, i % 8 == 0)
    info = {
        "trainHidden" if training else "hidden": h,
        "trainScores" if training else "scores": s,
    }
    if not training:
        math, label = locker.general(tok, i)
        _, math_scores, err, count = collect_rows(tail, cache, [math], arms, device)
        info.update(mathScores=math_scores[:, 0], arithmetic=label)
        n += count
        error = max(error, err)
    if cache.get_seq_length() != ids.shape[1] or audit != {
        k: t._version for k, t in tensors(cache).items()
    }:
        raise ValueError("Mutation across independent orders")
    prefix = "train" if training else "test"
    info[prefix + "ProjectionMax"] = error
    info[prefix + "CacheBytes"] = sum(
        t.numel() * t.element_size() for t in values.values()
    )
    info[prefix + "Tokens"] = ids.numel() + n
    return info


@torch.no_grad()
def collect(name, tail, tok, obs, ep, device):
    raw = {}
    with ExitStack() as stack:
        cuda, meter = _gpu(stack)
        for training in (True, False):
            prefix = "train" if training else "test"
            cuda.reset_peak_memory_stats()
            t = clock(device)
            mj = _energy(meter)
            cases = []
            for i in range(64):
                bit = 0 if training else int(ep["choice"][i])
                pairs = obs["train" if training else "future"][i]
                cases.append(measure(tail, tok, i, bit, pairs, device, training))
                if i % 8 == 7:
                    print(name, prefix, i + 1, flush=True)
            raw[prefix + "Seconds"] = np.asarray(clock(device) - t)
            raw[prefix + "mJ"] = np.array([mj, _energy(meter)])
            raw[prefix + "Peak"] = np.asarray(cuda.max_memory_allocated())
            raw.update({k: np.stack([r[k] for r in cases]) for k in cases[0]})
    return raw


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        study=data,
        base=8778,
        capture=collect,
        layout="Delivery train 64 x 5 arms x 16. Locker test 64 x 7 arms x 4. Final normalized state and native digit scores. Arithmetic uses native scores. Times, energy counters and allocated peaks include all arms, state hooks, head checks and repeats. Token counts exclude diagnostic repeats.",
    )
