"""Capture the frozen FFN input with only the question replaced."""

import numpy as np
import rtm_repair_memodayselectgain_data as m
from rtm_repair_memodayfocusgpu_measure import exclusive
from rtm_repair_memodaytailcost_layer import early
from rtm_repair_memodaytailpair_layer import setup, timed


def train(net, tok, gemma):
    block = net.model.language_model.layers[16]
    panels, times, lengths = [], [], []
    for source, n, _ in m.TRAIN:
        neutral = m.neutral(source.read(n))
        groups = []
        for j in range(16):
            ids, pos = setup(tok, neutral, j)
            lengths.append((int(pos[1].sum()) + 32, ids.numel()))
            x, cost = timed(early, net, block, gemma, ids, pos, "avgX")
            groups.append(x.cpu().numpy())
            times.append(cost)
            del x
        exclusive()
        print("Training context group", n, flush=True)
        panels.append(np.stack(groups, axis=1).reshape(2, 64, 4, -1))
    return {
        "neutral": np.stack(panels),
        "ns": np.array(times).reshape(5, 16, 3),
        "lengths": np.array(lengths).reshape(5, 16, 2),
    }
