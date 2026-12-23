"""R8683/4. Evaluate the partner on the same signed facts in reverse order."""

import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaystatus_layer as layer
import rtm_repair_memodaysubject_data as data
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodaycontext_run import asarray, validate
from rtm_repair_memodayepisode_sql import factors
from rtm_repair_memodaystatus_run import run
from rtm_repair_memodaystatus_sql import infer
from rtm_repair_memodaysubject_clock import benchmark

scope = layer.scope


def paired(
    tail,
    tok,
    public,
    ep,
    device,
    a,
    lines,
    base,
    p,
    order,
    dates,
    history,
    center,
    w,
    linear,
    writer,
    raw,
    j,
    out,
):
    swap = public["swap"]
    partner = torch.as_tensor(swap, device=device)[p]
    rec = layer.pick(a, p)
    other = layer.pick(a, partner)
    current = infer(ep["base"], ep["newProbe"], ep["current"]).reshape(-1, 2)[order]
    active = history[p.cpu().numpy(), order // 4]
    receipts = []
    native = []
    for damaged in (False, True, False):
        signed = current * (-active if damaged else active)
        s = a["h"].new_tensor(signed)
        first = layer.intervene(tail, rec, w, s)[0]
        alt, src, delta = layer.intervene(tail, other, w, s.flip(-1))
        z = (first + alt) / 2
        day = scope.lookup(z, dates)
        predicted, edit = scope.write(tail, rec, writer, day, "internal")
        receipts.append(torch.cat((z[:, None], predicted), dim=1))
        if len(receipts) == 1:
            for idx, dx, expected in (
                (partner, delta, src[:, 0]),
                (partner, -delta, src[:, 1]),
                (p, edit, predicted),
            ):
                actual, _ = validate(tail, lines, idx, dx, expected, False)
                native.append(asarray(actual))
            general = live.general(tail, tok, public["general"], device, base, edit)
    if j == 0:
        timing = benchmark(
            tail,
            a,
            ep,
            center,
            w,
            linear,
            writer,
            raw[:, :2].contiguous(),
            device,
            history,
            swap,
        )
        out.update({"paired_" + k: v for k, v in timing.items()})
    return {
        "pairedReceipt": asarray(torch.stack(receipts)),
        "pairedNative": np.stack(native),
        "pairedGeneral": general,
    }


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        config=data,
        first=8681,
        history=factors,
        extension=paired,
    )
