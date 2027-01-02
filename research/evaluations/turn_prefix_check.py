"""Audit causal masking on invented prefixes using the same real GGUF weights."""

import argparse
import json

import numpy as np
import torch
from turn_data import Field, Public
from turn_neural import encode


def compare(tag):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    torch.manual_seed(476101001)
    fields = (
        Field("area", "Requested area", False, ()),
        Field("route", "Selected route", False, ()),
    )
    prefix = (
        ("USER", "West on route five"),
        ("SYSTEM", "Which area?"),
        ("USER", "West valley"),
    )

    def long(name):
        return (
            ("SYSTEM", "Would you prefer " + name + "?"),
            ("USER", "Use " + name + " instead"),
        )

    rows = [
        prefix + long("north"),
        prefix + long("south"),
        prefix,
        (("USER", "East on route nine"),) + prefix[1:],
    ]
    views, _, _ = encode(tag, [Public("Offline", fields, seq) for seq in rows])

    def vectors(v):
        return np.vstack([v.ends[:2], *v.contexts[:2]])

    a, b, c, d = map(vectors, views)

    def diff(x, y):
        return float(np.linalg.norm(x - y) / np.linalg.norm(x))

    changed = diff(a, b)
    truncated = diff(a, c)
    control = diff(a, d)
    future = diff(views[0].ends[-1], views[1].ends[-1])
    if max(changed, truncated) > 1e-4 or min(control, future) <= 1e-4:
        raise ValueError("Causal control mismatch")
    return {
        "tag": tag,
        "future_edit": changed,
        "future_removed": truncated,
        "past_edit": control,
        "edited_suffix": future,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=["06", "17"])
    print(json.dumps(compare(parser.parse_args().size), sort_keys=True))
