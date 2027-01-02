"""Route relation evidence separately from two individual records at fixed context."""

import rtm_repair_memofixedmix_layer as fixed
import torch

WEIGHTS = fixed.WEIGHTS
PATHS = fixed.PATHS[:9]
VARIANTS = ("split", "uniform", "whole", "reverse")
rms = fixed.rms


def blends(key, other, witness):
    """Return weights × variants per row. Negative favors the original relation."""
    if (
        key.ndim != 3
        or key.shape[1:] != (3, 19)
        or not len(key)
        or key.shape != other.shape
        or witness.shape != (len(key),)
        or key.dtype != torch.float32
        or other.dtype != key.dtype
        or witness.dtype
        not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.float32)
        or key.device != other.device
        or key.device != witness.device
        or not torch.isfinite(key).all()
        or not torch.isfinite(other).all()
        or not ((witness == -1) | (witness == 0) | (witness == 1)).all()
    ):
        raise ValueError("Expected aligned float32 keys and one signed witness per row")
    uniform = fixed._mix(key, other)
    s = witness[:, None, None, None]
    whole = torch.where(
        s > 0, other[:, None], torch.where(s < 0, key[:, None], uniform)
    )
    split = uniform.clone()
    split[:, :, 2] = whole[:, :, 2]
    reverse = uniform.clone()
    reverse[:, :, 2:] = torch.where(
        s > 0,
        key[:, None, 2:],
        torch.where(s < 0, other[:, None, 2:], uniform[:, :, 2:]),
    )
    return torch.stack((split, uniform, whole, reverse), dim=2)


@torch.no_grad()
def measure(tail, rec, models, key, other, trust, witness):
    """Read two endpoints and three split weights with nine paths on one frozen prompt.

    The internal path additionally reads the three competing variants at each
    weight. Its split displacements are returned for independent live tests.
    """
    variants = blends(key, other, witness)
    h = rec["h"]
    n = len(key)
    if (
        h.shape != (n, tail.width)
        or rec["skip"].shape != h.shape
        or rec["aux"].ndim != 2
        or len(rec["aux"]) != n
        or rec["logits"].shape != (n, 2)
        or trust.shape != (n, 2)
        or set(models) != set(PATHS[:7])
        or any(models[path].mode != path for path in PATHS[:5])
    ):
        raise ValueError("Expected aligned prompt states, trust and seven readers")
    if any(
        x.dtype != key.dtype or x.device != key.device
        for x in (h, rec["skip"], rec["aux"], rec["logits"], trust)
    ):
        raise ValueError("Expected float32 inputs on one device")
    final = tail.replay(h, rec["skip"], rec["aux"])
    keys = torch.cat((key[:, None], other[:, None], variants[:, :, 0]), dim=1)
    repeated = trust.repeat_interleave(5, dim=0)
    reads = []
    for path in PATHS:
        if path == "disabled":
            logits = rec["logits"][:, None].expand(-1, 5, -1)
        elif path in ("wide", "statewide"):
            args = (h.repeat_interleave(5, dim=0),) if path == "statewide" else ()
            logits = models[path](keys.flatten(0, 1), repeated, *args).reshape(n, 5, 2)
        else:
            reader = models["internal" if path == "drop joint" else path]
            x = keys
            if path == "drop joint":
                x = keys.clone()
                x[:, :, 2] = 0
            elif path == "internal":
                x = torch.cat((keys, variants[:, :, 1:].flatten(1, 2)), dim=1)
            t = (
                trust.repeat_interleave(x.shape[1], dim=0)
                if path == "internal"
                else repeated
            )
            delta = fixed._displacement(reader, h, final, x, t)
            logits = fixed._project(tail, rec, final, delta, path == "external")
            if path == "internal":
                live = delta[:, 2:5]
                alternatives = logits[:, 5:].reshape(n, 3, 3, 2)
        reads.append(logits[:, :5])
    scores = torch.stack(reads, dim=2)
    if not all(torch.isfinite(x).all() for x in (scores, alternatives, live)):
        raise ValueError("Nonfinite witness readout")
    return {
        "endpoint": scores[:, :2],
        "step": scores[:, 2:],
        "other": alternatives,
        "delta": live,
    }
