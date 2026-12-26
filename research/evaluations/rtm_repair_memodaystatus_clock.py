"""Post-encoding comparisons. All readers use the same on-device signs and dates."""

import numpy as np
import rtm_repair_memodaystatus_layer as layer
import torch
from rtm_repair_memodayprofile_clock import measure
from rtm_repair_memodayprofile_data import schedule
from rtm_repair_memodaystatus_sql import infer

scope = layer.scope


def design():
    rng = np.random.default_rng(865704)
    return (
        rng.permutation(np.tile(np.arange(128), 2)),
        schedule(rng, 128),
    )


def benchmark(tail, a, ep, ctr, w, linear, writer, basis, device, factors=None):
    order, plan = design()
    signed = infer(ep["base"], ep["newProbe"], ep["current"])
    flags = a["h"].new_tensor(signed.reshape(-1, 2)[order])
    pair = torch.as_tensor(ep["dates"][order // 4], device=device)

    prior = None
    if factors is not None:
        prior = flags.new_tensor(factors[np.arange(256), order // 4])

    def entry(k):
        def run(i):
            start = (i % 32) * 8
            rows = slice(start, start + 8)
            status = flags[rows]
            if prior is not None:
                status = status * prior[rows]
            if k < 2:
                rec = layer.pick(a, rows)
                z = layer.intervene(tail, rec, w, status)[0]
            elif k == 2:
                z = layer.direct(a["h"][rows], ctr, linear, status)
            else:
                z = layer.compiled(basis[rows], status)
            days = scope.lookup(z, pair[rows])
            if k == 0:
                days = scope.write(tail, rec, writer, days, "internal")[0].argmax(1)
            return days.cpu().numpy()

        return run

    time, timed = measure([entry(k) for k in range(4)], plan, device)
    return {"time": time, "timedPred": timed, "order": order, "plan": plan}
