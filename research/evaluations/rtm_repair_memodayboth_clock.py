"""Meter the new and old internal decisions and the corresponding direct paths."""

import numpy as np
import rtm_repair_memodayboth_layer as layer
import rtm_repair_memodayrank_layer as rank
import rtm_repair_memodayscope_layer as scope
import torch
from rtm_repair_memodaygain_clock import _encode
from rtm_repair_memodayjoule_meter import measure
from rtm_repair_memodaylatency_run import RuleFront
from rtm_repair_memodayselect_clock import design


@torch.no_grad()
def benchmark(tail, tok, public, ep, head, ranked, writer, direction, device):
    order = design()[0]
    rows = np.arange(256).reshape(32, 8)
    forwards, tokens = np.zeros((2, 32, 4), dtype=np.int64)

    def entry(k):
        def run(i):
            shown, other, days = front.fetch(rows[i], order[i])
            pair = torch.as_tensor(days, device=device)
            rec, calls, count = _encode(
                tail, tok, shown if k == 3 else shown + other, device
            )
            if k == 3:
                a = rec
                z = layer.project(head, layer.states(a), 2)[:, 0]
            else:
                a, b = (
                    {key: x[idx] for key, x in rec.items()}
                    for idx in (slice(0, 8), slice(8, None))
                )
                if k == 1:
                    z = rank.steer(tail, a, b, ranked)[0]
                else:
                    u, v = layer.scores(head, a, b)
                    z = (u + v)[:, 0]
                    if k == 0:
                        z = layer.intervene(tail, a, b, direction, z)[0]
            choice = scope.lookup(z, pair)
            if k < 2:
                choice = scope.write(tail, a, writer, choice, "internal")[0].argmax(-1)
            forwards[i, k], tokens[i, k] = calls, count
            return choice.cpu().numpy()

        return run

    with RuleFront(public, ep) as front:
        result = measure([entry(i) for i in range(4)], device)
        sql = front.calls
    if sql != 2304:
        raise ValueError("Two current observations per request, including warmups")
    result.update(
        timedOrder=order, forwards=forwards, tokenCount=tokens, calls=np.array(sql)
    )
    return result
