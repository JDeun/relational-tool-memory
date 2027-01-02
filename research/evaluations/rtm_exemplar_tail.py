"""Replay a reported exemplar through the frozen final MLP on three other requests."""

from time import perf_counter

import numpy as np
import rtm_context_bind as tail
import torch
from rtm_context_policy import unit

ARMS = ("joint", "episode", "relation", "sham", "off")
SEED = 593102


def _validate(name, x, question):
    if name not in ("qwen", "gemma") or x["mlpInput"].ndim != 4 or x["gate"].ndim != 4:
        raise ValueError("Expected a known backbone and grouped displays")
    d = x["mlpInput"].shape[-1]
    shapes = {
        "noteH": (40, 4, d),
        "errorH": (40, 2, d),
        "mlpInput": (40, 4, 2, d),
        "residual": (40, 4, 2, d),
        "gate": (40, 4, 2, x["gate"].shape[-1]),
        "logits": (40, 4, 2, 2),
    }
    for key, shape in shapes.items():
        a = x[key]
        if a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
            raise ValueError(f"Invalid frozen inputs for {key}")
    ids = np.asarray(question["tokenIds"])
    if (
        d < 1
        or ids.shape != (2,)
        or ids.dtype.kind not in "iu"
        or ids[0] == ids[1]
        or ids.min() < 0
    ):
        raise ValueError("Invalid hidden width or choice token IDs")


def _replay(net, name, x, tool, episodes, errors, perm, question):
    # In increasing target order, skip the request that provided the exemplar.
    i, f, rank, order = np.indices((4, 2, 3, 2)).reshape(4, -1)
    j = rank + (rank >= i)
    target = x["mlpInput"][tool, j, order].astype(float)
    length = 0.1 * np.linalg.norm(target, axis=1, keepdims=True)
    episode = length * episodes[i]
    # The report indexes the stored diagnostic, independently of its A/B display.
    relation = length * unit(errors[f] - errors[1 - f])
    values = np.stack(
        (
            target + episode + relation,
            target + episode,
            target + relation,
            target + episode[:, perm] + relation[:, perm],
            target,
        )
    )
    rows = {k: x[k][tool, j, order] for k in ("residual", "gate")}
    h = tail.forward_tail(net, rows, values, name)
    scores = tail.logits(net, h, list(question["tokenIds"]), question["softcap"])
    if scores.shape != (5, 48, 2) or not np.isfinite(scores).all():
        raise ArithmeticError("Invalid exemplar replay")
    gap = float(abs(scores[-1] - x["logits"][tool, j, order]).max())
    if gap > 0.001:
        raise ArithmeticError(f"No-write replay mismatch {gap}")
    scores = scores.transpose(1, 0, 2).reshape(4, 2, 3, 2, 5, 2)
    return scores, h.reshape(5, 4, 2, 3, 2, -1), gap, int(h.shape[0] * h.shape[1])


@torch.no_grad()
def evaluate(net, name, x, meta):
    """Return replay checks and raw logits for all reports, retaining both displays."""
    start = perf_counter()
    question = meta["question"]
    _validate(name, x, question)
    notes = x["noteH"].astype(float)
    center = notes[:16].reshape(64, -1).mean(axis=0)
    episodes = unit(notes - center)
    perm = np.random.default_rng(SEED).permutation(len(center))
    scores = np.empty((40, 4, 2, 3, 2, 5, 2))
    main = extra = 0
    worst = 0.0
    checked = []
    for tool in range(40):
        inputs = (net, name, x, tool, episodes[tool])
        errors = x["errorH"][tool].astype(float)
        output, hidden, gap, rows = _replay(*inputs, errors, perm, question)
        scores[tool] = output
        worst = max(worst, gap)
        main += rows
        if tool in (0, 39):
            # Change the actual record assignments and run the MLP again.
            for swap in (True, False):
                errors = errors[::-1].copy()
                repeat, h, gap, rows = _replay(*inputs, errors, perm, question)
                extra += rows
                worst = max(worst, gap)
                if not torch.equal(h, hidden.flip(2) if swap else hidden):
                    raise ArithmeticError("Incorrect role swap or failed restoration")
                np.testing.assert_array_equal(
                    repeat, output[:, ::-1] if swap else output
                )
            checked.append(tool)
    status = {
        "replayError": worst,
        "restored": 0,
        "checkedTools": checked,
        "mainRows": main,
        "auditRows": extra,
        "forwardRows": main + extra,
        "tailSeconds": perf_counter() - start,
    }
    return status, {"logits": scores}
