"""GROMMET. Infer the hidden error family from separate tool histories."""

import rtm_repair_memodaydory_jackstay_law as law
import rtm_repair_memodaydory_staysail_gate as g
import torch

SEEDS = range(1511101, 1511109)
PANELS = law.PANELS
PREFIXES = (0, 4, 16)


def ordinary_only(panel):
    keep = panel.correction < 2
    return panel._replace(
        **{
            name: value[keep]
            for name, value in panel._asdict().items()
            if name != "events"
        }
    )


def scene(seed, split, ordinary=False):
    panels = law.scene(seed, split)
    if ordinary:
        return {k: ordinary_only(v) for k, v in panels.items()}
    return panels


def evidence(seed, split):
    """Separate from the scene RNG. Each pair is an earlier, unrelated event."""
    if split not in (0, 1):
        raise ValueError("Use training split 0 or validation split 1")
    rng = torch.Generator().manual_seed(1000 * seed + 383 + split)
    independent = torch.randint(4, (8, 16, 2), generator=rng) == 0
    shared = independent[:, :, :1].expand_as(independent)
    return {
        k: (shared if k.endswith("Shared") else independent).clone() for k in PANELS
    }


def posterior(history):
    """P(shared | history) under p=1/4 and equal prior probability."""
    if (
        history.ndim != 3
        or history.shape[-1] != 2
        or not ((history == 0) | (history == 1)).all()
    ):
        raise ValueError("Expected binary histories [tools, observations, 2]")
    a, b = history.unbind(2)
    equal = (a == b).all(1)
    # When there are no mismatches, P(history | independent) divided by
    # P(history | shared) is exactly (3/4)^n00 (1/4)^n11.
    chance = torch.where(a.bool(), 0.25, 0.75).double().prod(1)
    return equal.double() / (1 + chance)


def table(logits, labels, family):
    """Training P(observed signs, true signs | family), not row-normalized."""
    cells = 16 * family + 4 * law.cw.setting(logits) + law.cw.setting(labels)
    counts = torch.bincount(cells, minlength=32).reshape(2, 4, 4)
    mass = 0.25 * counts.double() + 0.5
    return mass / mass.sum((1, 2), keepdim=True)


def mix(tables, hard, weight):
    """Condition on a request's signs after mixing the two joint laws."""
    observed = law.cw.setting(hard)
    masses = tables[torch.arange(len(hard)), :, observed]
    p = weight[:, None]
    joint = (1 - p) * masses[:, 0] + p * masses[:, 1]
    return joint / joint.sum(1, keepdim=True)


def _train(train):
    """Share each double exclusion in the two outer calibration directions."""
    x = torch.cat([train[k].x for k in PANELS])[:, : g.TOKENS].contiguous()
    y = torch.cat([train[k].forced for k in PANELS])
    tools = torch.cat([train[k].tools for k in PANELS])
    _, group = tools.unique(sorted=True, return_inverse=True)
    keep, idx = law.folds(group)
    full = len(idx) - 1
    paths = g._paths()
    with torch.enable_grad():
        theta = torch.cat([g._train(x, y, mask, paths[-1]) for mask in keep.split(8)])
    family = law.family_ids(len(x) // len(PANELS))
    oof = g._read(x, theta[idx[full, group]], paths)
    tables = []
    for i in range(full):
        rows = group != i
        nested = g._read(x[rows], theta[idx[i, group[rows]]], paths)
        tables.append(table(nested.hard_logits, y[rows], family[rows]))
    tables.append(table(oof.hard_logits, y, family))
    return oof, group, torch.stack(tables), theta[idx[full, full]]


def _estimate(hard, soft, tables, tools, history):
    result = {}
    for n in PREFIXES:
        weight = posterior(history[:, :n])[tools]
        joint = mix(tables, hard, weight)
        if not (joint.isfinite().all() and (joint > 0).all()):
            raise ArithmeticError("Invalid mixture")
        result[n] = law.Estimate(hard, soft, joint, law.independent(joint))
    return result


def _validation(x, tools, history, theta, full):
    """No panel name, other requests' outcomes, positions or target labels."""
    tokens = x[:, : g.TOKENS].contiguous()
    held = g._read(tokens, theta.expand(len(x), -1), g._paths())
    tables = full.expand(len(x), -1, -1, -1)
    return _estimate(held.hard_logits, held.logits, tables, tools, history)


@torch.inference_mode(False)
@torch.no_grad()
def fit(train, valid, train_history, valid_history):
    """Map history length to panel to Estimate. Training rows precede validation."""
    previous = torch.get_num_threads()
    try:
        if previous != 1:
            torch.set_num_threads(1)
        oof, group, tables, theta = _train(train)
        result = {n: {} for n in PREFIXES}
        start = 0
        for key in PANELS:
            t = train[key]
            rows = slice(start, start + len(t.x))
            start = rows.stop
            trained = _estimate(
                oof.hard_logits[rows],
                oof.logits[rows],
                tables[group[rows]],
                t.tools,
                train_history[key],
            )
            v = valid[key]
            validation = _validation(
                v.x, v.tools, valid_history[key], theta, tables[-1]
            )
            for n in PREFIXES:
                result[n][key] = law.Estimate(
                    *(
                        torch.cat((a, b))
                        for a, b in zip(trained[n], validation[n], strict=True)
                    )
                )
        return result
    finally:
        if previous != 1:
            torch.set_num_threads(previous)
