"""Assign new movement evidence to destinations supported by the same observation."""

import json

import rtm_repair_memodaydory_braepondwren as prev
import torch
from rtm_repair_memodaydory_suncoveoriole import (
    DEST,
    INV,
    LEAVE,
    G,
    S,
    a,
    close,
    evidence479,
    lift478,
    project,
    safe477,
    scale479,
    step,
)

SEEDS = range(454501001, 454501009)


def sparse_c479(last, reset, coef, sign, obs, prep, q0, q1):
    x, _, _, g = last
    (left, mid, m, h), weights, _, r = prep
    bit = x + r[:, None, :, None] * (x.flip(-1) - x)
    factor = torch.where(LEAVE, q1[..., None], q0[..., None])
    routed = bit[:, :, :, None] * factor[:, None, :, :, None]
    here, via, _, fast = routed.unbind(3)
    by_phase = routed * h[:, None, :, :, None]
    stage = by_phase[:, :, :, 0] + by_phase[:, :, G, 1] + by_phase[:, :, INV, 2]
    short = 0.9 * here + 0.05 * (via[:, :, G] + fast[:, :, S])
    first = here * left[:, None, :, None]
    second = here * mid[:, None, :, None] + (via * m[:, None, :, None])[:, :, G]
    mix = g[:, None, None, None]
    before = mix * stage + (1 - mix) * short
    weighted = before * obs
    z = weighted.flatten(1).sum(1)
    post = weighted / z[:, None, None, None]
    ra, rb = lift478(reset)
    u = (mix * first + (1 - mix) * short * ra[:, None, :, None]) * obs
    v = (mix * second + (1 - mix) * short * rb[:, None, :, None]) * obs
    phase = step.details473(weighted, u, v, reset)
    signal = (stage * obs).flatten(1).sum(1)
    state = (
        post,
        phase,
        step.rates473(before, post, sign, coef),
        0.05 + 0.9 * g * signal / z,
    )
    raw = (bit[:, :, :, None] * obs[:, :, DEST]).sum((1, 4)) * weights
    source = torch.stack([(raw * mask).sum(2) for mask in (~LEAVE, LEAVE)], 2)
    return state, z, source, raw * factor / z[:, None, None]


def dense_c479(last, reset, coef, sign, obs, prep, q0, q1):
    x, table, rates, g = last
    _, _, p, _ = prep
    separate = x[:, None] * torch.eye(10, dtype=x.dtype)[None, :, None, :, None]
    # Enumerate source and destination phases and use the original bit transition.
    h, d = step.prev.dense_move472(step.uplift(separate, table[:, None]), rates)
    mix = g[:, None, None, None, None]
    base = mix * h + (1 - mix) * step.uplift(d, reset[:, None])
    moved = torch.arange(10)[:, None] != torch.as_tensor(step.LABEL)[None]
    like = obs[:, :, step.LABEL]
    joint0 = base * like[:, None]
    raw = torch.stack(
        [
            (joint0 * mask[None, :, None, :, None]).sum((2, 3, 4))
            for mask in (~moved, moved)
        ],
        2,
    )
    weight = torch.where(moved, q1[..., None], q0[..., None])[:, :, None, :, None]
    full = base * weight
    close(full.sum((2, 3, 4)), x.sum((1, 3)))
    close((full * moved[None, :, None, :, None]).sum((2, 3, 4)), x.sum((1, 3)) * p * q1)
    prior = full.sum(1)
    joint = prior * like
    z = joint.flatten(1).sum(1)
    post = project(joint) / z[:, None, None, None]
    phase = torch.where(
        post.sum((1, 3))[:, None, step.LABEL, None] > 0, step.return_table(joint), reset
    )
    signal = ((h * weight).sum(1) * like).flatten(1).sum(1)
    state = (
        post,
        phase,
        step.rates473(project(prior), post, sign, coef),
        0.05 + 0.9 * g * signal / z,
    )
    flows = project((full * like[:, None]).flatten(0, 1)).reshape(len(x), 10, 2, 10, 2)
    return state, z, raw, flows.sum((2, 4)) / z[:, None, None]


def arrive479(flow, weights, values, dense, role):
    def collapse(rows):
        if dense:
            return rows.sum(1)
        stay, g, twice, s = rows.unbind(2)
        return stay + g[:, G] + twice[:, INV] + s[:, S]

    if role == "source":
        return weights, values
    count = collapse(flow)
    if role == "unlink":
        return count, count * values.sum(1, keepdim=True)
    return count, collapse(flow * (values / safe477(weights))[..., None])


def path_c479(
    context,
    coef,
    w,
    role="live",
    record=False,
    borrow=None,
    policy=prev.compact479,
    evidence=evidence479,
):
    start, reset, at, seq, dense = context
    tab0 = reset if dense else step.compact473(reset)
    blank = start.new_zeros(len(at), 10)
    one = torch.ones_like(blank)
    mem = (blank,) * 2
    out, tags, notes, scores = [], [], [], []
    advance = dense_c479 if dense else sparse_c479
    last = None
    for t, (sign, mask, tab, obs, basic) in enumerate(seq):
        if role == "noverify":
            obs = basic
        start_mem = (at >= 0) & (t >= at)
        use = (at >= 0) & (t > at)
        if t == 0:
            state, z = a.initial476(start, reset, coef, sign, obs, dense)
            pred = state[0]
            delta = p = shifted = blank
        else:
            x, phase, rates, g = last
            prep = a.routes478(step.compact473(phase) if dense else phase, rates, g)
            p = prep[2]
            delta = policy(mem, p, w, role)
            if role == "shared":
                delta = (x.sum((1, 3)) * delta).sum(1, keepdim=True).expand_as(p)
            if role == "reverse":
                delta = -delta
            if role == "roll":
                delta = delta.roll(1, 1)
            if role == "zero":
                delta = blank
            if borrow is not None:
                delta = borrow[:, t]
            delta = torch.where(use[:, None], delta, 0.0)
            q0, q1 = scale479(p, delta)
            shifted = p * q1
            args = last, tab0, coef, sign, obs, prep
            state, z, raw, flow = advance(*args, q0, q1)
            pred = state[0]
            if role in ("held", "open", "cut", "pastonly", "trust"):
                ref, size, other, baseline = advance(*args, one, one)
                if role == "pastonly":
                    pred = ref[0]
                elif role == "trust":
                    state = (*state[:3], ref[3])
                else:
                    state, z, raw, flow = ref, size, other, baseline
                    if role == "cut":
                        pred = torch.where(
                            (at + 1 == t)[:, None, None, None], pred, state[0]
                        )
                    q0 = q1 = one
            norm, source, signal = evidence(raw, p, q0, q1)
            if role == "prior":
                routing = prep[1] * torch.where(LEAVE, q1[..., None], q0[..., None])
                flow = routing * source[..., None]
                if dense:
                    dest = DEST[None].expand(len(flow), -1, -1)
                    flow = flow.new_zeros(len(flow), 10, 10).scatter_add(2, dest, flow)
            weight, value = arrive479(flow, source, signal, dense, role)
            if record:
                close(norm, z)
                close(flow.sum(2), source)
                close(value.sum(1), signal.sum(1))
                assert (value.abs().sum(1) <= signal.abs().sum(1) + 1.0e-12).all()
                if role not in ("prior", "source"):
                    close(weight, state[0].sum((1, 3)))
                close(weight.sum(1), torch.ones_like(z))
                close(q0 * (1 - p) + q1 * p, one)
                assert (value.abs() <= weight + 1.0e-12).all()
            fade = 0.0 if role == "last" else 0.85
            update = (mem[0] * fade + value, mem[1] * fade + weight)
            write = (start_mem & (at == t)) if role == "freeze" else start_mem
            mem = tuple(
                torch.where(write[:, None], u, v)
                for u, v in zip(update, mem, strict=True)
            )
        last = state
        scores.append(delta)
        ans = a.read476(pred, mask, tab, dense)
        out.append(ans)
        if record:
            close(state[0].flatten(1).sum(1), torch.ones_like(z))
            note = torch.cat(
                (a.flat476(state, dense), *mem, p, delta, shifted, z[:, None]), 1
            )
            notes.append(note)
            tags.append(a.fingerprint(note, ans, reset, start_mem))
    return (
        torch.stack(out, 1),
        tags,
        torch.stack(notes, 1) if record else None,
        torch.stack(scores, 1),
    )


FITS = (*prev.prev.FITS, "unlink", "prior")
ROLES = (*prev.prev.ROLES, "source", "unlink", "prior")


def fit_c479(batch, coef):
    return prev.fit_b479(batch, coef), *a.train478(batch, coef, FITS, path_c479)


def research_c479(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_b479(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["compact479"] = pred.pop("switch")
    pred["compact_check479"] = pred.pop("switch_check")
    return a.experiment478(
        data,
        public,
        calls,
        coef,
        pred,
        errors,
        info,
        previous,
        params,
        "arrival",
        "c479",
        ROLES,
        path_c479,
    )


def study(seeds):
    return a.run_study475(seeds, research_c479, fit_c479)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
