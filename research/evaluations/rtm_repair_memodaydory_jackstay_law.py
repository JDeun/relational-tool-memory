"""JACKSTAY. Matched distance and error conditions, nested calibration."""

from itertools import combinations, product
from typing import NamedTuple

import rtm_repair_memodaydory_cutwater as cw
import rtm_repair_memodaydory_staysail as ss
import rtm_repair_memodaydory_staysail_gate as g
import torch

SEEDS = range(1501101, 1501109)
PANELS = ("shortIndependent", "shortShared", "longIndependent", "longShared")


class Estimate(NamedTuple):
    """Rows are training then validation. Probability columns are 00,01,10,11."""

    hard: torch.Tensor
    soft: torch.Tensor
    joint: torch.Tensor
    product: torch.Tensor


def corrupt(signs, errors, shared):
    """One draw per situation, reused by the two expressions."""
    flips = errors[:, :1].expand(-1, 2) if shared else errors
    return signs * (1 - 2 * flips.long().repeat_interleave(2, dim=0))


def shorten(long):
    """Move all three complete tokens within their blocks, including noise."""
    rows = torch.arange(len(long.x))[:, None]
    near = long.value - 2
    x = long.x.clone()
    x[rows, near] = long.x[rows, long.value]
    x[rows, long.value] = long.x[rows, near]
    return long._replace(x=x, value=near, gap=long.gap - 2)


def scene(seed, split):
    if split not in (0, 1):
        raise ValueError("Use training split 0 or validation split 1")
    rng = torch.Generator().manual_seed(1000 * seed + 151 + split)

    def noise(*shape):
        return torch.randn(*shape, dtype=ss.b.DTYPE, generator=rng)

    factors = list(product(range(8), (-1, 1), (-1, 1), range(4), range(2)))
    tools, left, right, correction, _ = torch.tensor(factors).T
    signs = torch.stack((left, right), 1)
    n = len(tools)
    rows = torch.arange(n)
    order = ((noise(n // 2) > 0).long()[:, None] ^ torch.arange(2)).flatten()
    gap = 3 + tools % 2
    starts, actions = [], []
    for length, reverse in zip(gap.tolist(), order.tolist(), strict=True):
        decoy = int(torch.randint(3, (), generator=rng))
        extra = torch.randint(5, (18 - 3 * (length + 1),), generator=rng)
        slack = torch.bincount(extra, minlength=5).tolist()
        marker, edit = ss.layout(length, reverse, decoy, slack)
        starts.append(marker)
        actions.append(edit)
    marker, edit = torch.tensor(starts), torch.tensor(actions)
    value = marker + gap[:, None]
    base = 0.13 * noise(8, 1, 8)[tools] + 0.16 * noise(n, 20, 8)
    base[rows, marker[:, 0], 0] += 1.8
    base[rows, marker[:, 1], 1] += 1.8
    base[rows, marker[:, 2], :2] -= 1.2
    nuisance = (noise(n // 2) > 0).long().repeat_interleave(2) * 2 - 1
    base[rows, value[:, 2], 2] += nuisance
    base[rows[:, None], value, 3] += 1.5
    base[rows, edit, 4 + correction] += 1.9
    orientation = (noise(8) > 0).long()
    roles = torch.stack((orientation, 1 - orientation), 1)
    events = tuple(
        tuple(ss.b.history(role, i % 2) for role in pair)
        for i, pair in enumerate(roles.tolist())
    )
    forced = torch.tensor(
        [ss.b.responses(a, b, c) for _, a, b, c, _ in factors], dtype=base.dtype
    )
    errors = torch.randint(4, (n // 2, 2), generator=rng) == 0

    def panel(shared):
        x = base.clone()
        x[rows[:, None], value[:, :2], 2] += corrupt(signs, errors, shared)
        return ss.Scene(
            x,
            tools,
            events,
            forced,
            roles[tools],
            correction,
            order,
            marker,
            value,
            edit,
            gap,
        )

    independent, shared = panel(False), panel(True)
    return dict(
        zip(
            PANELS,
            (shorten(independent), shorten(shared), independent, shared),
            strict=True,
        )
    )


def folds(group):
    """Map an unordered pair of exclusions to one fit. Last index means none."""
    count = int(group.max()) + 1
    if count < 3 or len(group.unique()) != count:
        raise ValueError("Need three or more contiguous groups starting at zero")
    idx = torch.zeros((count + 1, count + 1), dtype=torch.long)
    keep = [torch.ones_like(group, dtype=torch.bool)]
    for i in range(count):
        idx[i, i] = idx[count, i] = idx[i, count] = len(keep)
        keep.append(group != i)
    for i, j in combinations(range(count), 2):
        idx[i, j] = idx[j, i] = len(keep)
        keep.append((group != i) & (group != j))
    return torch.stack(keep), idx


def calibrate(hard, forced, family):
    """Two families x four observed settings x four post-edit true settings."""
    cells = 16 * family + 4 * cw.setting(hard) + cw.setting(forced)
    counts = torch.bincount(cells, minlength=32).reshape(2, 4, 4)
    # Four copies of a situation per family (two gaps and two expressions).
    mass = 0.25 * counts.double() + 0.5
    return mass / mass.sum(2, keepdim=True)


def independent(joint):
    """Product distribution using the same two empirical marginals."""
    grid = joint.reshape(-1, 2, 2)
    return (grid.sum(2, keepdim=True) * grid.sum(1, keepdim=True)).flatten(1)


def family_ids(n):
    return torch.tensor([int(k.endswith("Shared")) for k in PANELS]).repeat_interleave(
        n
    )


def _fit(train, valid):
    # Do not fetch any validation truth, layout or tool labels.
    x = torch.cat([train[k].x for k in PANELS])[:, : g.TOKENS].contiguous()
    y = torch.cat([train[k].forced for k in PANELS])
    tools = torch.cat([train[k].tools for k in PANELS])
    _, group = tools.unique(sorted=True, return_inverse=True)
    keep, idx = folds(group)
    full = len(idx) - 1
    paths = g._paths()
    with torch.enable_grad():
        # Vectorized independent Adam folds. Bound the temporary activation
        # buffers while sharing every double exclusion in both directions.
        theta = torch.cat([g._train(x, y, mask, paths[-1]) for mask in keep.split(8)])
    n = len(x) // len(PANELS)
    family = family_ids(n)
    oof = g._read(x, theta[idx[full, group]], paths)
    tables = []
    for i in range(full):
        rows = group != i
        # For an outer row of tool i, a calibration example from j must
        # not use i even indirectly via the fit that produced its logits.
        nested = g._read(x[rows], theta[idx[i, group[rows]]], paths)
        tables.append(calibrate(nested.hard_logits, y[rows], family[rows]))
    tables.append(calibrate(oof.hard_logits, y, family))
    tables = torch.stack(tables)
    joint = tables[group, family, cw.setting(oof.hard_logits)]
    z = torch.cat([valid[k].x for k in PANELS])[:, : g.TOKENS].contiguous()
    m = len(z) // len(PANELS)
    held = g._read(z, theta[idx[full, full]].expand(len(z), -1), paths)
    valid_joint = tables[full, family_ids(m), cw.setting(held.hard_logits)]

    def join(a, b):
        return torch.cat(
            (a.reshape(len(PANELS), n, -1), b.reshape(len(PANELS), m, -1)), dim=1
        )

    hard = join(oof.hard_logits, held.hard_logits)
    soft = join(oof.logits, held.logits)
    prob = join(joint, valid_joint)
    if not all(z.isfinite().all() for z in (hard, soft, prob)):
        raise ArithmeticError("Nonfinite JACKSTAY prediction")
    return {
        k: Estimate(hard[i], soft[i], prob[i], independent(prob[i]))
        for i, k in enumerate(PANELS)
    }


@torch.inference_mode(False)
@torch.no_grad()
def fit(train, valid):
    """Pool conditions for selection. Calibrate by family, never by distance."""
    previous = torch.get_num_threads()
    try:
        if previous != 1:
            torch.set_num_threads(1)
        return _fit(train, valid)
    finally:
        if previous != 1:
            torch.set_num_threads(previous)
