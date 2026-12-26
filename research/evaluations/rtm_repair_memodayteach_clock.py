"""Measure one-view distillation, direct readers and the original paired reader."""

import math

import numpy as np
import rtm_repair_memodayrank_layer as rank
import rtm_repair_memodayscope_layer as scope
import torch
from rtm_repair_memodaygain_clock import _encode, _unit
from rtm_repair_memodayjoule_meter import measure
from rtm_repair_memodaylatency_run import RuleFront
from rtm_repair_memodayselect_clock import design


def feature(rec, center):
    """Center and normalize the two sites separately on the same original view."""
    h, final = rec["h"], rec["final"]
    if (
        h.ndim != 2
        or h.shape != final.shape
        or center.shape != (2, h.shape[1])
        or center.dtype != torch.double
    ):
        raise ValueError("Expected aligned first-view states and two float64 centers")
    a = _unit(h.double() - center[0])
    b = _unit(final.double() - center[1])
    return torch.cat((a, b), dim=1) / math.sqrt(2)


def _score(rec, center, w, bias):
    x = feature(rec, center)
    if (
        w.shape != (x.shape[1],)
        or bias.ndim != 0
        or w.dtype != torch.double
        or bias.dtype != torch.double
    ):
        raise ValueError("Expected a float64 ridge vector and scalar intercept")
    return x @ w + bias


def student(rec, weights):
    return _score(rec, weights["center"], weights["soft"], weights["bias"])


def steer(tail, rec, weights):
    """Compare opposite edits on one hidden state, preserving both actual changes."""
    score = student(rec, weights)
    direction = weights["oriented"]
    if direction.shape != (rec["h"].shape[1],) or direction.dtype != torch.float32:
        raise ValueError("Expected one oriented float32 steering direction")
    edit = score.tanh().float()[:, None] * direction
    plus, dp = scope.source_logits(tail, rec, edit)
    minus, dm = scope.source_logits(tail, rec, -edit)
    return (
        scope.contrast(plus, minus),
        torch.stack((plus, minus)),
        torch.stack((dp, dm)),
        score,
    )


@torch.no_grad()
def benchmark(tail, tok, public, episodes, weights, device):
    """Meter one-view internal, soft direct, hard direct and paired internal paths."""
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
            inputs = marked + other if arm == 3 else marked
            rec, calls, tokens = _encode(tail, tok, inputs, device)
            if arm == 0:
                margin = steer(tail, rec, weights)[0]
            elif arm == 1:
                margin = student(rec, weights)
            elif arm == 2:
                margin = _score(
                    rec, weights["center"], weights["hard"], weights["hardBias"]
                )
            else:
                n = len(marked)
                right = {k: v[n:] for k, v in rec.items()}
                rec = {k: v[:n] for k, v in rec.items()}
                margin = rank.steer(tail, rec, right, weights["rank"])[0]
                masks[i, arm] = True
                extra[arm] += len(other)
            day = scope.lookup(margin, pairs)
            if arm in (0, 3):
                logits, _ = scope.write(tail, rec, weights["internal"], day, "internal")
                day = logits.argmax(-1)
            forwards[i, arm] = calls
            token_count[i, arm] = tokens
            return day.cpu().numpy()

        return run

    with RuleFront(public, episodes) as front:
        result = measure([entry(a) for a in range(4)], device)
        sql = np.array(front.calls)
    if sql != 36 * 4 * 8 * 2 or not np.array_equal(extra, [0, 0, 0, 288]):
        raise ValueError("Unexpected SQL or second-view totals including warmups")
    if result["timedPred"].shape != (32, 4, 8) or not np.all(
        masks.sum(2) == [0, 0, 0, 8]
    ):
        raise ValueError("Incorrect batch size or role-view budget")
    result.update(
        timedOrder=order,
        calls=sql,
        secondCount=extra,
        timedMask=masks,
        forwards=forwards,
        tokenCount=token_count,
    )
    return result
