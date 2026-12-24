"""Physical paths for pre-tokenized batches, without cross-request caches."""

import rtm_repair_memodaydory_core as c
import torch


def params(fits, tag, i, device):
    if tag == "base":
        return None
    name = "rtm" if tag in ("noRelation", "zero") else tag
    return tuple(torch.as_tensor(fits[name + k][i], device=device) for k in ("W", "V"))


@torch.no_grad()
def run(net, ids, loc, k, arm, values):
    pos = c.positions(loc)
    x = net.encode(ids)
    state = x
    after = None
    if arm in ("rtm", "zero", "noRelation", "post"):
        f = c.features(x, pos, remove=arm == "noRelation")

        def change(s):
            delta = c.writer(s, pos, f, values)
            return c.shifted(s, pos, delta * 0 if arm == "zero" else delta)

        if arm == "post":
            after = change
        else:
            state = change(x)
    elif arm not in ("base", "directX", "directZ"):
        raise ValueError(arm)
    z = net.finish(x, k, state, after)
    answer = c.margin(net, z, pos)
    if arm in ("directX", "directZ"):
        f = c.features(x if arm == "directX" else z, pos)
        answer = answer + (f @ values[0]).squeeze(-1)
    return answer
