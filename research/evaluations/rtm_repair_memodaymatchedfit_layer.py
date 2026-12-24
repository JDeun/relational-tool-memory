"""R9706-07. Apply four separately learned kernels to the same reports."""

import rtm_repair_memodaymatchedfit_data as m
from rtm_repair_memodayhinge_layer import capture as measure


def capture(net, tok, gemma, *, panel=None, policy=None):
    return measure(
        net, tok, gemma, training=m.read(9704 + int(gemma)), panel=panel, policy=policy
    )
