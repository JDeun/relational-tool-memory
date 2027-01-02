"""R8586/87. Measure actual on-demand second reads in batches of eight."""

import numpy as np
import rtm_repair_memodayrank_layer as rank
import rtm_repair_memodayscope_layer as scope
import rtm_repair_memodayselect_layer as single
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodaylatency_run import RuleFront
from rtm_repair_memodayprofile_clock import measure
from rtm_repair_memodayprofile_data import schedule


def design():
    rng = np.random.default_rng(858404)
    orders = rng.permutation(np.tile(np.arange(32), 8)).reshape(32, 8)
    return orders, schedule(rng, 32)


def _encode(tail, tok, texts, device):
    """Group equal lengths within this call only. Restore query order."""
    lines = [list(tok(s, add_special_tokens=True).input_ids) for s in texts]
    rec = {}
    for rows, tokens in live._batches(lines, device):
        for key, values in tail.collect(tokens).items():
            if key not in rec:
                rec[key] = values.new_empty((len(lines), values.size(1)))
            rec[key].index_copy_(0, rows, values)
    return rec


def _linear_pair(left, right, both, means):
    diff = left.float() - right.float()
    return scope.linear(scope.normalized(diff, means["final"]), both["linearF"])


@torch.no_grad()
def benchmark(tail, tok, public, episodes, first, center, both, means, device):
    """Time two selective paths, always dual and single, including SQL and return."""
    order, plan = design()
    prompts = np.arange(256).reshape(32, 8)
    masks = np.zeros((32, 4, 8), dtype=bool)
    extra = np.zeros(4, dtype=np.int64)

    def entry(arm):
        def run(i):
            marked, other, days = front.fetch(prompts[i], order[i])
            pairs = torch.as_tensor(days, device=device)
            # The measured prefix overwrites any mask left by warmup.
            mask = masks[i, arm]
            mask.fill(False)
            if arm == 2:
                # Both views are known up front. Allow joint length batching.
                rec = _encode(tail, tok, marked + other, device)
                left, right = rec["final"].chunk(2)
                margin = _linear_pair(left, right, both, means)
                mask.fill(True)
                extra[arm] += len(other)
            else:
                rec = _encode(tail, tok, marked, device)
                mode = "internal" if arm == 0 else "linearF"
                margin = single.score(tail, rec, center, first[mode], mode)
                if arm != 3:
                    indices = torch.argsort(margin.abs(), stable=True)[:2]
                    rows = indices.tolist()
                    mask[rows] = True
                    requested = [other[j] for j in rows]
                    right = _encode(tail, tok, requested, device)
                    extra[arm] += len(requested)
                    if arm == 0:
                        left = scope.pick(rec, indices)
                        check = rank.steer(tail, left, right, both["rank"])[0]
                    else:
                        check = _linear_pair(
                            rec["final"][indices], right["final"], both, means
                        )
                    margin[indices] = check
            day = scope.lookup(margin, pairs)
            if arm == 0:
                logits, _ = scope.write(tail, rec, both["internal"], day, "internal")
                day = logits.argmax(-1)
            return day.cpu().numpy()

        return run

    with RuleFront(public, episodes) as front:
        time, pred = measure(
            [entry(a) for a in range(4)], plan, device=device, warmups=4
        )
        calls = np.array(front.calls)
    if calls != 36 * 4 * 8 * 2 or not np.all(extra == [72, 72, 288, 0]):
        raise ValueError("Wrong number of SQL reads or second views")
    if pred.shape != (32, 4, 8) or not np.all(masks.sum(2) == [2, 2, 8, 0]):
        raise ValueError("Incorrect batch size or verification budget")
    return {
        "time": time,
        "timedPred": pred,
        "timedOrder": order,
        "calls": calls,
        "secondCount": extra,
        "timedMask": masks,
        "plan": plan,
    }
