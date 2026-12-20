"""Numeric-only feed for last-block replay."""

import hashlib

import numpy as np

REG = "14c56d13acb644b75f39dd438b2e34264667fe61"
INPUTS = ("noteH", "errorH", "mlpInput", "residual", "gate", "logits")


def digest(x):
    if set(x) != set(INPUTS):
        raise ValueError("Unexpected input keys")
    sha = hashlib.sha256()
    for key in INPUTS:
        a = np.ascontiguousarray(x[key])
        if a.dtype.kind != "f" or not np.isfinite(a).all():
            raise ValueError("Non-finite or non-floating input")
        sha.update(f"{key}|{a.dtype.str}|{a.shape}|".encode("ascii"))
        sha.update(a.tobytes())
    return sha.hexdigest()
