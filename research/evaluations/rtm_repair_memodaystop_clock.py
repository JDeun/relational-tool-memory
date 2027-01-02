"""Time optional rereads against the same first-pass and fixed-budget policies."""

import numpy as np
import rtm_repair_memodayrank_layer as rank
import rtm_repair_memodayscope_layer as scope
import rtm_repair_memodayselect_layer as single
import torch
from rtm_repair_memodaygain_clock import _encode, priority
from rtm_repair_memodayjoule_clock import _direct
from rtm_repair_memodayjoule_meter import measure
from rtm_repair_memodaylatency_run import RuleFront
from rtm_repair_memodayselect_clock import _linear_pair, design

THRESHOLD = 0.30


def _top(scores, fixed):
    if (
        scores.dtype != torch.double
        or scores.ndim == 0
        or not scores.numel()
        or scores.shape[-1] % 8
    ):
        raise ValueError("Expected complete groups of eight float64 gains")
    groups = scores.reshape(-1, 8)
    ids = torch.argsort(groups, dim=1, descending=True, stable=True)[:, :2]
    if fixed:
        return ids
    # Mark unfilled slots without a device synchronization for dynamic indexing.
    return torch.where(groups.gather(1, ids) > THRESHOLD, ids, -1)


def select(scores, fixed=False):
    """Select at most two per eight in arrival order for ties, keeping shape."""
    ids = _top(scores, fixed)
    positions = torch.arange(8, device=scores.device)
    return (ids[:, :, None] == positions).any(1).reshape_as(scores)


@torch.no_grad()
def benchmark(tail, tok, public, episodes, first, center, both, means, device, gain):
    """Optional internal, optional linearF, single ridge, and fixed internal."""
    order = design()[0]
    prompts = np.arange(256).reshape(32, 8)
    masks = np.zeros((32, 4, 8), dtype=bool)
    extra = np.zeros(4, dtype=np.int64)
    forwards = np.zeros((32, 4), dtype=np.int64)
    token_count = np.zeros_like(forwards)

    def entry(arm):
        internal = arm in (0, 3)

        def run(i):
            marked, other, days = front.fetch(prompts[i], order[i])
            pairs = torch.as_tensor(days, device=device)
            rec, calls, tokens = _encode(tail, tok, marked, device)
            mask = masks[i, arm]
            mask.fill(False)
            if arm == 2:
                margin = _direct(rec, gain)
            else:
                mode = "internal" if internal else "linearF"
                margin = single.score(tail, rec, center, first[mode], mode)
                score = priority(rec, margin, gain, 0 if internal else 2)
                slots = _top(score, fixed=arm == 3)[0]
                rows = [j for j in slots.tolist() if j >= 0]
                if rows:
                    # Eligible entries form a prefix of descending scores.
                    indices = slots[: len(rows)]
                    mask[rows] = True
                    requested = [other[j] for j in rows]
                    right, second, added = _encode(tail, tok, requested, device)
                    calls += second
                    tokens += added
                    extra[arm] += len(rows)
                    if internal:
                        left = scope.pick(rec, indices)
                        updated = rank.steer(tail, left, right, both["rank"])[0]
                    else:
                        updated = _linear_pair(
                            rec["final"][indices], right["final"], both, means
                        )
                    margin[indices] = updated
            day = scope.lookup(margin, pairs)
            if internal:
                logits, _ = scope.write(tail, rec, both["internal"], day, "internal")
                day = logits.argmax(-1)
            forwards[i, arm] = calls
            token_count[i, arm] = tokens
            return day.cpu().numpy()

        return run

    with RuleFront(public, episodes) as front:
        result = measure([entry(a) for a in range(4)], device)
        sql = np.array(front.calls)
    counts = masks.sum(2)
    if sql != 36 * 4 * 8 * 2 or not np.array_equal(
        extra, counts.sum(0) + counts[:4].sum(0)
    ):
        raise ValueError("Inconsistent SQL or second-view totals including warmups")
    if (
        result["timedPred"].shape != (32, 4, 8)
        or (counts[:, :2] > 2).any()
        or counts[:, 2].any()
        or (counts[:, 3] != 2).any()
    ):
        raise ValueError("Incorrect batch size or verification budget")
    result.update(
        timedOrder=order,
        calls=sql,
        secondCount=extra,
        timedMask=masks,
        forwards=forwards,
        tokenCount=token_count,
    )
    return result
