"""Interpolate keys or bounded memory writes on one frozen prompt state."""

import torch
from rtm_repair_memoseparate_layer import LIMIT, rms

WEIGHTS = (0.25, 0.5, 0.75)
PATHS = (
    "internal",
    "external",
    "constant",
    "early",
    "unpaired",
    "wide",
    "statewide",
    "disabled",
    "drop joint",
    "drop both individuals",
)
STEP = ("internal", "external", "constant", "drop joint")


def _mix(old, fresh):
    """Insert an interpolation axis after the batch, weighting the new input."""
    w = old.new_tensor(WEIGHTS).view(1, -1, *([1] * (old.ndim - 1)))
    return torch.lerp(old[:, None], fresh[:, None], w)


def _displacement(reader, h, final, keys, trust):
    """Reader.forward through its bounded write, without running the tail."""
    n, count = keys.shape[:2]
    code = reader.encode(keys.flatten(0, 1), trust).reshape(n, count, 3, 4)
    state = torch.ones_like(h) if reader.mode == "constant" else h / rms(h)
    modulation = 1 + 0.25 * reader.condition(state).tanh()
    slots = code * modulation.view(n, 1, 3, 4)
    raw = reader.write(slots.flatten(2))
    base = final if reader.mode == "external" else h
    return rms(base)[:, None] * (LIMIT * (raw / LIMIT).tanh())


def _project(tail, rec, final, delta, external):
    n, count, width = delta.shape
    if external:
        updated = (final[:, None] + delta).reshape(-1, width)
    else:
        updated = tail.replay(
            (rec["h"][:, None] + delta).reshape(-1, width),
            rec["skip"].repeat_interleave(count, dim=0),
            rec["aux"].repeat_interleave(count, dim=0),
        )
    return tail.project(updated).reshape(n, count, 2)


@torch.no_grad()
def measure(tail, rec, models, key, other, trust):
    """Score both endpoints and three mixtures without changing prompt or trust.

    endpoint and feature follow PATHS. step follows STEP, with the external
    control written after the decoder tail. delta is the internal step for
    independent live checks. All mixtures use WEIGHTS in increasing order.
    """
    h = rec["h"]
    n = len(h)
    if (
        not n
        or h.shape != (n, tail.width)
        or rec["skip"].shape != h.shape
        or rec["aux"].ndim != 2
        or len(rec["aux"]) != n
        or rec["logits"].shape != (n, 2)
        or key.shape != (n, 3, 19)
        or other.shape != key.shape
        or trust.shape != (n, 2)
        or set(models) != set(PATHS[:7])
        or any(models[path].mode != path for path in PATHS[:5])
    ):
        raise ValueError("Expected aligned states, keys, trust and seven readers")
    inputs = (h, rec["skip"], rec["aux"], rec["logits"], key, other, trust)
    if any(x.dtype != torch.float32 or x.device != h.device for x in inputs):
        raise ValueError("Expected float32 inputs on the same device")

    # The external path uses exactly the unedited replay in Reader.forward.
    final = tail.replay(h, rec["skip"], rec["aux"])
    keys = torch.cat((key[:, None], other[:, None], _mix(key, other)), dim=1)
    count = keys.shape[1]
    repeated = trust.repeat_interleave(count, dim=0)
    reads, steps = [], []
    for path in PATHS:
        if path == "disabled":
            logits = rec["logits"][:, None].expand(-1, count, -1)
        elif path in ("wide", "statewide"):
            args = (h.repeat_interleave(count, dim=0),) if path == "statewide" else ()
            logits = models[path](keys.flatten(0, 1), repeated, *args).view(n, count, 2)
        else:
            x = keys
            if path in ("drop joint", "drop both individuals"):
                reader = models["internal"]
                x = keys.clone()
                if path == "drop joint":
                    x[:, :, 2] = 0
                else:
                    x[:, :, :2] = 0
            else:
                reader = models[path]
            delta = _displacement(reader, h, final, x, repeated)
            if path in STEP:
                # Interpolate after tanh clipping. Reuse the endpoint writes
                # rather than running the decoder to obtain them a second time.
                mix = _mix(delta[:, 0], delta[:, 1])
                if path == "internal":
                    live = mix
                delta = torch.cat((delta, mix), dim=1)
            logits = _project(tail, rec, final, delta, path == "external")
            if path in STEP:
                steps.append(logits[:, count:])
        reads.append(logits[:, :count])
    scores = torch.stack(reads, dim=2)
    step = torch.stack(steps, dim=2)
    if not all(torch.isfinite(v).all() for v in (scores, step, live)):
        raise ValueError("Nonfinite fixed-context readout")
    return {
        "endpoint": scores[:, :2],
        "feature": scores[:, 2:],
        "step": step,
        "delta": live,
    }
