"""PINTLE estimates without access to evaluation responses or probe outcomes."""

import numpy as np
import rtm_repair_memodaydory_bridle as br
import torch
from rtm_repair_memodaydory_gaff_ops import operator, ridge, unit

SLICES = (slice(0, 1), slice(1, 2), slice(2, 4))


def memory(history):
    """Infer two independent relationships per tool from matched interventions."""
    out = []
    for modes, refs in zip(history["events"], history["refs"], strict=True):
        group = []
        for events, cal in zip(modes, refs, strict=True):
            relation = br.infer(events, cal)
            if relation is None or relation.table not in (br.A, br.XOR):
                raise ValueError("Unidentified policy")
            group.append(
                [
                    int(relation.table == br.XOR),
                    relation.sign,
                    int(relation.drift > br.PROBE_ERROR),
                ]
            )
        out.append(group)
    info = np.asarray(out, dtype=np.int64)
    if info.shape != (8, 2, 3):
        raise ValueError("Expected two registered modes per tool")
    return info


def unique(ids, rows):
    """Keep one calibration observation per distinct fragment, not per mention."""
    indices = np.asarray(rows, dtype=np.int64)
    return [indices[np.unique(ids[indices, k], return_index=True)[1]] for k in range(3)]


def decode(features, ids, y, training):
    groups = unique(ids, training)
    coefs = []
    values = []
    for j, (positions, cols) in enumerate(zip(groups, SLICES, strict=True)):
        x = unit(features[ids[:, j]])
        w = ridge(x[positions], y[positions, cols])
        coefs.append(w)
        values.append((x @ w).clamp(-1, 1))
    return torch.cat(values, dim=-1), coefs


def bins(scores):
    return torch.stack(
        [scores[:, k].abs().amin(-1) >= 0.5 for k in SLICES], dim=1
    ).long()


def reliability(low, deep, y, ids):
    counts = torch.zeros((3, 2, 4), dtype=torch.long)
    labels = y > 0
    groups = bins(low)
    for j, (positions, k) in enumerate(
        zip(unique(ids, range(len(y))), SLICES, strict=True)
    ):
        miss = ((low[:, k] > 0) != labels[:, k]).any(-1)
        again = ((deep[:, k] > 0) != labels[:, k]).any(-1)
        for i in positions:
            counts[j, groups[i, j], int(miss[i]) * 2 + int(again[i])] += 1
    # Columns 2 and 1 are fixed and lost, respectively. Column 3 is
    # the persistent error and cannot be credited to a deeper read.
    return counts, counts[:, :, 2] > counts[:, :, 1]


def choose(low, deep, gates):
    pick = gates[torch.arange(3), bins(low)]
    mask = pick[:, [0, 1, 2, 2]]
    return torch.where(mask, deep, low), pick


def fit_parts(features, ids, y, tools):
    n = len(y)
    if set(tools) != set(range(8)) or len(tools) != n:
        raise ValueError("Expected eight training tools")
    outputs = []
    columns = []
    models = []
    for level in features:
        values, params = decode(level, ids, y, range(n))
        outputs.append(values)
        models.append(params)
    for level in (features[1], features[2]):
        held = torch.empty_like(y)
        for t in range(8):
            keep = np.flatnonzero(tools != t)
            left = np.flatnonzero(tools == t)
            if np.intersect1d(ids[left], ids[keep]).size:
                raise ValueError("Shared fragment across tool holdout")
            pred, _ = decode(level, ids, y, keep)
            held[left] = pred[left]
        columns.append(held)
    counts, gates = reliability(*columns, y, ids)
    selected, picks = choose(outputs[1], outputs[2], gates)
    audit = {
        "held": torch.stack(columns),
        "counts": counts,
        "gates": gates,
        "picked": picks,
        "scores": torch.stack(outputs),
    }
    for i, params in enumerate(models):
        for j, w in enumerate(params):
            audit[f"axis_{i}_{j}"] = w
    return outputs, selected, models[1][0][:, 0], audit


def separate(values, role, hard=False):
    """All signs are pre-polarity. Roles are estimated table indices."""
    z = values.repeat_interleave(2, dim=0)
    v, n = z[:, :2].unbind(-1)
    if hard:
        v = 2.0 * (v > 0).to(z) - 1.0
        n = 2.0 * (n > 0).to(z) - 1.0
    # An active policy reverses the command only for the XOR convention.
    slope = torch.where(role.bool(), -n, torch.ones_like(n))
    return v, slope, operator(z[:, 2:], hard)


def direct(values, role, hard=False):
    v, slope, c = separate(values, role, hard)
    return c.slope * slope * v + c.offset


def requested(values, role, mask):
    """Logical deeper reads for the policy, not the collected feature count."""
    _, _, fix = separate(values, role)
    active = ~fix.constant
    return mask.repeat_interleave(2, dim=0) & torch.stack(
        (active, active & role.bool(), torch.ones_like(active)), dim=1
    )
