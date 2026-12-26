"""Time paired and ordinary post-encoding decisions on the same eight orders."""

import numpy as np
import rtm_repair_memodaystatus_layer as layer
import torch
from rtm_repair_memodayprofile_clock import measure
from rtm_repair_memodaystatus_clock import design
from rtm_repair_memodaystatus_sql import infer

scope = layer.scope


def benchmark(tail, a, ep, ctr, w, linear, writer, basis, device, factors, swap):
    """Use the first seed's ordinary (++,+-) basis and cached prompt records."""
    ids = np.arange(256)
    if (
        swap.shape != (256,)
        or swap.dtype.kind not in "iu"
        or not np.array_equal(np.sort(swap), ids)
        or np.any(swap == ids)
        or not np.array_equal(swap[swap], ids)
    ):
        raise ValueError("Expected 128 disjoint prompt pairs")
    if basis.shape != (256, 2) or factors.shape != (256, 32, 2):
        raise ValueError("Expected two source scores and two signs per order")
    order, plan = design()
    signed = infer(ep["base"], ep["newProbe"], ep["current"])
    flags = a["h"].new_tensor(signed.reshape(-1, 2)[order])
    prior = flags.new_tensor(factors[ids, order // 4])
    pair = torch.as_tensor(ep["dates"][order // 4], device=device)
    partner = torch.as_tensor(
        np.ascontiguousarray(swap), dtype=torch.long, device=device
    )
    # Sign exchange preserves (++), but maps (+-) to (-+). The intervention
    # contrast is odd, so only the partner's second basis value changes sign.
    symmetric = (basis + basis[partner] * basis.new_tensor([1, -1])) / 2

    def entry(k):
        def run(i):
            start = (i % 32) * 8
            rows = slice(start, start + 8)
            status = flags[rows] * prior[rows]
            if k < 2:
                rec = layer.pick(a, rows)
                z = layer.intervene(tail, rec, w, status)[0]
                if k == 0:
                    other = layer.intervene(
                        tail, layer.pick(a, partner[rows]), w, status.flip(-1)
                    )[0]
                    z = (z + other) / 2
                days = scope.lookup(z, pair[rows])
                days = scope.write(tail, rec, writer, days, "internal")[0].argmax(1)
            elif k == 2:
                z = layer.direct(a["h"][rows], ctr, linear, status)
                other = layer.direct(
                    a["h"][partner[rows]], ctr, linear, status.flip(-1)
                )
                days = scope.lookup((z + other) / 2, pair[rows])
            else:
                z = layer.compiled(symmetric[rows], status)
                days = scope.lookup(z, pair[rows])
            return days.cpu().numpy()

        return run

    time, timed = measure([entry(k) for k in range(4)], plan, device)
    return {"time": time, "timedPred": timed, "order": order, "plan": plan}
