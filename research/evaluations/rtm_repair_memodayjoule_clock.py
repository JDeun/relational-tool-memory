"""Meter two selective paths, a first-view ridge and a paired direct control."""

import math

import numpy as np
import rtm_repair_memodayrank_layer as rank
import rtm_repair_memodayscope_layer as scope
import rtm_repair_memodayselect_layer as single
import torch
from rtm_repair_memodaygain_clock import _encode, _unit, priority
from rtm_repair_memodaylatency_run import RuleFront
from rtm_repair_memodayselect_clock import _linear_pair, design


def _direct(rec, gain):
    """R8604 arm 22. Read only the two first-view states and calibration weights."""
    h, final = rec["h"], rec["final"]
    if (
        h.ndim != 2
        or h.shape != final.shape
        or gain["center"].shape != (2, h.shape[1])
        or gain["direct"].shape != (2 * h.shape[1],)
        or gain["intercept"].ndim != 0
        or any(
            gain[k].dtype != torch.float64 for k in ("center", "direct", "intercept")
        )
    ):
        raise ValueError(
            "Expected aligned first views and double precision ridge parameters"
        )
    x = _unit(h.double() - gain["center"][0])
    y = _unit(final.double() - gain["center"][1])
    features = torch.cat((x, y), dim=1) / math.sqrt(2)
    return features @ gain["direct"] + gain["intercept"]


@torch.no_grad()
def benchmark(
    tail, tok, public, episodes, first, center, both, means, device, gain, name
):
    """Run R8604 arms 0, 10, 22, then arm 24 for Qwen or 17 for Gemma."""
    from rtm_repair_memodayjoule_meter import measure

    if name not in ("qwen", "gemma"):
        raise ValueError("Expected a model-specific paired direct reader")
    order = design()[0]
    prompts = np.arange(256).reshape(32, 8)
    masks = np.zeros((32, 4, 8), dtype=bool)
    extra = np.zeros(4, dtype=np.int64)
    forwards = np.zeros((32, 4), dtype=np.int64)
    token_count = np.zeros_like(forwards)

    def entry(arm):
        def run(i):
            marked, other, days = front.fetch(prompts[i], order[i])
            pairs = torch.as_tensor(days, device=device)
            mask = masks[i, arm]
            mask.fill(False)
            texts = marked + other if arm == 3 else marked
            rec, calls, tokens = _encode(tail, tok, texts, device)
            if arm == 3:
                if name == "qwen":
                    a, b = rec["h"].chunk(2)
                    diff = (a.float() - b.float()).double()
                    margin = (diff - gain["ridgeMean"]) @ gain["ridge"]
                else:
                    a, b = rec["final"].chunk(2)
                    margin = _linear_pair(a, b, both, means)
                mask.fill(True)
                extra[arm] += len(other)
            elif arm == 2:
                margin = _direct(rec, gain)
            else:
                mode = "internal" if arm == 0 else "linearF"
                margin = single.score(tail, rec, center, first[mode], mode)
                expected = priority(rec, margin, gain, 2 * arm)
                indices = torch.argsort(expected, descending=True, stable=True)[:2]
                rows = indices.tolist()
                mask[rows] = True
                requested = [other[j] for j in rows]
                right, second, added = _encode(tail, tok, requested, device)
                calls += second
                tokens += added
                extra[arm] += len(requested)
                if arm == 0:
                    left = scope.pick(rec, indices)
                    updated = rank.steer(tail, left, right, both["rank"])[0]
                else:
                    updated = _linear_pair(
                        rec["final"][indices], right["final"], both, means
                    )
                margin[indices] = updated
            day = scope.lookup(margin, pairs)
            if arm == 0:
                logits, _ = scope.write(tail, rec, both["internal"], day, "internal")
                day = logits.argmax(-1)
            forwards[i, arm] = calls
            token_count[i, arm] = tokens
            return day.cpu().numpy()

        return run

    with RuleFront(public, episodes) as front:
        result = measure([entry(a) for a in range(4)], device)
        sql = np.array(front.calls)
    if sql != 36 * 4 * 8 * 2 or not np.all(extra == [72, 72, 0, 288]):
        raise ValueError("Wrong number of SQL reads or second views")
    if result["timedPred"].shape != (32, 4, 8) or not np.all(
        masks.sum(2) == [2, 2, 0, 8]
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
