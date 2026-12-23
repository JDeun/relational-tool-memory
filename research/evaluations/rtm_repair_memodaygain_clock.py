"""R8602/03. Time actual selective reads with learned expected gain."""

import math

import numpy as np
import rtm_repair_memodayrank_layer as rank
import rtm_repair_memodayscope_layer as scope
import rtm_repair_memodayselect_layer as single
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodaylatency_run import RuleFront
from rtm_repair_memodayprofile_clock import measure
from rtm_repair_memodayselect_clock import _linear_pair, design


def _unit(x):
    norm = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    return x / torch.where(norm > 0, norm, 1.0)


def priority(rec, margin, gain, reader):
    """Expected change from checking, using only the first view and its margin."""
    h, final = (
        _unit(rec[key].double() - gain["center"][i])
        for i, key in enumerate(("h", "final"))
    )
    x = torch.cat((h, final), dim=1) / math.sqrt(2)
    sign = (margin >= 0).double()[:, None] * 2 - 1
    t = margin.double().tanh()[:, None]
    features = torch.cat((x, sign * x, sign, t.abs(), t), dim=1)
    return features @ gain["weight"][reader, :, 0] + gain["bias"][reader, 0]


def _encode(tail, tok, texts, device):
    """Count actual forwards and unpadded input tokens in this call."""
    lines = [list(tok(text, add_special_tokens=True).input_ids) for text in texts]
    rec = {}
    forwards = tokens_read = 0
    for rows, tokens in live._batches(lines, device):
        values = tail.collect(tokens)
        forwards += 1
        tokens_read += tokens.numel()
        for key, x in values.items():
            if key not in rec:
                rec[key] = x.new_empty((len(lines), x.size(1)))
            rec[key].index_copy_(0, rows, x)
    return rec, forwards, tokens_read


@torch.no_grad()
def benchmark(tail, tok, public, episodes, first, center, both, means, device, gain):
    """Time internal and linear selection, then grouped linear and ridge readers."""
    order, plan = design()
    prompts = np.arange(256).reshape(32, 8)
    masks = np.zeros((32, 4, 8), dtype=bool)
    extra = np.zeros(4, dtype=np.int64)
    forwards = np.zeros((32, 4), dtype=np.int64)
    token_count = np.zeros_like(forwards)

    def entry(arm):
        def run(i):
            marked, other, days = front.fetch(prompts[i], order[i])
            pairs = torch.as_tensor(days, device=device)
            # Measured batches overwrite masks and counts for the warmup prefix.
            mask = masks[i, arm]
            mask.fill(False)
            if arm >= 2:
                rec, calls, tokens = _encode(tail, tok, marked + other, device)
                if arm == 2:
                    a, b = rec["final"].chunk(2)
                    margin = _linear_pair(a, b, both, means)
                else:
                    a, b = rec["h"].chunk(2)
                    # Match the stored training and test differences before centering.
                    diff = (a.float() - b.float()).double()
                    margin = (diff - gain["ridgeMean"]) @ gain["ridge"]
                mask.fill(True)
                extra[arm] += len(other)
            else:
                rec, calls, tokens = _encode(tail, tok, marked, device)
                mode = "internal" if arm == 0 else "linearF"
                margin = single.score(tail, rec, center, first[mode], mode)
                gain_score = priority(rec, margin, gain, 0 if arm == 0 else 2)
                indices = torch.argsort(gain_score, descending=True, stable=True)[:2]
                rows = indices.tolist()
                mask[rows] = True
                requested = [other[j] for j in rows]
                right, second, added = _encode(tail, tok, requested, device)
                calls += second
                tokens += added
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
            forwards[i, arm] = calls
            token_count[i, arm] = tokens
            return day.cpu().numpy()

        return run

    with RuleFront(public, episodes) as front:
        time, pred = measure(
            [entry(a) for a in range(4)], plan, device=device, warmups=4
        )
        sql = np.array(front.calls)
    if sql != 36 * 4 * 8 * 2 or not np.all(extra == [72, 72, 288, 288]):
        raise ValueError("Wrong number of SQL reads or second views")
    if pred.shape != (32, 4, 8) or not np.all(masks.sum(2) == [2, 2, 8, 8]):
        raise ValueError("Incorrect batch size or verification budget")
    return {
        "time": time,
        "timedPred": pred,
        "timedOrder": order,
        "calls": sql,
        "secondCount": extra,
        "timedMask": masks,
        "plan": plan,
        "forwards": forwards,
        "tokenCount": token_count,
    }
