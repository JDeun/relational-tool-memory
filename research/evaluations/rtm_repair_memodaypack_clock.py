"""R8595/96. Isolate length batching with two views for every request."""

import numpy as np
import rtm_repair_memodayrank_layer as rank
import rtm_repair_memodayscope_layer as scope
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodaylatency_run import RuleFront
from rtm_repair_memodayprofile_clock import measure
from rtm_repair_memodayselect_clock import _linear_pair, design


def _encode(tail, tok, texts, separate, device):
    """Change only which rows can share a forward, preserving row order."""
    lines = [list(tok(text, add_special_tokens=True).input_ids) for text in texts]
    step = 8 if separate else 16
    rec = {}
    count = 0
    for start in range(0, 16, step):
        group = slice(start, start + step)
        for rows, tokens in live._batches(lines[group], device):
            values = tail.collect(tokens)
            count += 1
            for key, x in values.items():
                if key not in rec:
                    rec[key] = x.new_empty((16, x.size(1)))
                rec[key][group].index_copy_(0, rows, x)
    return {k: v[:8] for k, v in rec.items()}, {k: v[8:] for k, v in rec.items()}, count


@torch.no_grad()
def benchmark(tail, tok, public, episodes, both, means, device):
    """Measure grouped and split execution for each frozen dual reader."""
    order, plan = design()
    prompts = np.arange(256).reshape(32, 8)
    forwards = np.zeros((32, 4), dtype=np.int64)

    def entry(arm):
        def run(i):
            marked, other, days = front.fetch(prompts[i], order[i])
            pairs = torch.as_tensor(days, device=device)
            # Measured calls overwrite the warmup prefix.
            left, right, forwards[i, arm] = _encode(
                tail, tok, marked + other, arm % 2, device
            )
            if arm < 2:
                score = _linear_pair(left["final"], right["final"], both, means)
            else:
                score = rank.steer(tail, left, right, both["rank"])[0]
            day = scope.lookup(score, pairs)
            if arm >= 2:
                logits, _ = scope.write(tail, left, both["internal"], day, "internal")
                day = logits.argmax(-1)
            return day.cpu().numpy()

        return run

    with RuleFront(public, episodes) as front:
        time, pred = measure(
            [entry(a) for a in range(4)], plan, device=device, warmups=4
        )
        calls = np.array(front.calls)
    # Descriptive only. No lengths, tokens or features are reused during timing.
    lengths = np.array(
        [
            [
                len(tok(str(text), add_special_tokens=True).input_ids)
                for text in public[key]
            ]
            for key in ("marked", "other")
        ],
        dtype=np.int64,
    ).T.copy()
    if calls != 36 * 4 * 8 * 2 or pred.shape != (32, 4, 8) or lengths.shape != (256, 2):
        raise ValueError("Invalid dual-view workload")
    return {
        "time": time,
        "timedPred": pred,
        "timedOrder": order,
        "calls": calls,
        "lengths": lengths,
        "forwards": forwards,
        "plan": plan,
    }
