"""R9746. Independently reconstruct sites, direct outputs and decisions."""

import numpy as np
import rtm_repair_memodayloopfit_data as m
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodayhinge_counts import contexts
from rtm_repair_memodayhinge_verify import eq, observe
from rtm_repair_memodayloopfit_physical import physical
from rtm_repair_memodayprobepriority_verify import intervals


def report():
    panel, bank, policy, seal, s = map(m.read, (9737, 9738, 9739, 9744, 9745))
    ix, prior = observe(bank, seal, policy, 973801)
    raw = [m.read(n) for n in (9742, 9743)]
    for i, row in enumerate(raw):
        eq(seal["scores"][i], row["grid"])
        eq(row["grid"][0], row["grid"][11])
        eq(row["grid"][0, :, ::-1], row["grid"][10])
    errors, loss, hooks = map(
        np.stack, zip(*[physical(v, panel, i) for i, v in enumerate(raw)], strict=True)
    )
    y = _labels(panel["index"], 973701).reshape(16, 16, 2)
    first = contexts(seal["scores"][:, :15], ix, prior, bank["truth"], y)
    tail = contexts(seal["scores"][:, 3:], ix, ix, bank["truth"], y)
    ct = np.concatenate((first, tail[:, :, -3:]), axis=2)
    eq(s["context"], ct)
    mean = ct.mean(-2).sum(-1)
    eq(s["mean"], mean)
    eq(s["groups"].sum(-1), mean)
    gain = mean[:, :, :1] - mean
    eq(s["gain"], gain)
    ci = intervals(ct)
    np.testing.assert_allclose(s["ci"], ci, atol=1e-10, rtol=0, equal_nan=False)
    passed = (
        (gain[:, 0] >= 1)
        & (gain[:, 1] >= 1)
        & (ci[:, :2, :, 0].min(1) > 0)
        & (gain[:, 2] >= -1)
    )
    wins = (
        (gain[:, 0] >= 8)
        & (ci[:, 0, :, 0] > 0)
        & (gain[:, 1] >= -1)
        & (gain[:, 2] >= -1)
    )
    flags = {
        "internal": wins[:, 2:6].all(1)
        & wins[:, 7]
        & wins[:, 12:14].all(1)
        & wins[:, 15:].all(1),
        "better": passed[:, 6],
        "feedback": passed[:, 6] & passed[:, 1] & passed[:, 9] & passed[:, 14],
    }
    for k, val in flags.items():
        eq(s[k], val)
        flags[k] = val & hooks
    return m.meta(
        9746,
        [9329, 9486, 9590, 9598, 9619, 9620, 9621, 9668, *range(9737, 9746)],
        "FP64 feedback shifts, learned and plain direct projections, SQL replay and recovery, training prediction errors and paired intervals.",
    ), {
        "errors": errors,
        "lossError": loss,
        "hooks": hooks,
        "reproduced": np.asarray(True),
        **flags,
    }


if __name__ == "__main__":
    m.io.save(m.file(9746, "verify"), *report())
