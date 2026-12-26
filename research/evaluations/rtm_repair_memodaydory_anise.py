"""ANISE. Share the same conditional likelihood across selection and posterior update."""

import json

import rtm_repair_memodaydory_robin as r
import torch
import torch.nn.functional as F

DT = r.DT
MODES = ("mid", "late", "output", "direct", "fixed", "split")


def decode(params, feature):
    ans = feature @ params[4] + params[5]
    pred = (feature @ params[6] + params[7]).reshape(-1, 6, 4)
    cond = torch.stack([F.logsigmoid(-pred), F.logsigmoid(pred)], 2)
    return ans, cond


def observe(stack, params, mode, z, q, exact=False, treatment="trained"):
    """Issue the choice distribution before seeing any potential responses."""
    if mode not in MODES:
        raise ValueError("unknown readout")
    base = "mid" if mode in ("fixed", "split") else mode
    if mode == "fixed":
        treatment = "fixed"
    state = r.start(stack, len(z), base)
    for depth, signal in enumerate(
        (z[:, :3], torch.cat((z[:, 3:], 2 * q[:, None] - 1), 1))
    ):
        old = state if base == "direct" else r.o.recover(state)
        write, _ = r.update(params, old, signal, q, depth, treatment)
        if base == "direct":
            state = write
            hidden = torch.zeros(len(z), 8, dtype=DT)
        else:
            hidden, state = r.o.step(
                stack,
                state,
                r.MODES[base],
                torch.full((len(z),), 4 + depth),
                write,
                direct=exact,
            )
    vec = state if base == "direct" else r.o.recover(state)
    ans, cond = decode(params, torch.cat([vec, hidden], 1))
    return ans, ans.log_softmax(-1)[:, None, None, :] + cond, (state, hidden)


def receive(stack, params, mode, memory, q, actions, signs, exact=False):
    state, hidden = memory
    if mode == "split":
        signal = (
            F.one_hot(actions // 2, 3).to(DT)
            * ((2 * signs - 1) * (1 + actions % 2))[:, None]
        )
        state, logits, _, _ = r.step(stack, params, "mid", state, signal, q, 2, exact)
        return logits, state
    # Recover the same sufficient inputs. No truth or teacher target is supplied.
    vec = state if mode == "direct" else r.o.recover(state)
    ans, cond = decode(params, torch.cat([vec, hidden], 1))
    logits = ans + cond[torch.arange(len(q)), actions, signs]
    write = F.pad(logits, (0, 2))
    if mode == "direct":
        return logits, write
    site = r.MODES["mid" if mode == "fixed" else mode]
    _, state = r.o.step(
        stack, state, site, torch.full((len(q),), 6), write, direct=exact
    )
    return r.o.recover(state)[:, :4], state


def forward(stack, params, mode, batch, exact=False, treatment="trained"):
    z, q, actions, signs = batch[:4]
    ans, joint, memory = observe(stack, params, mode, z, q, exact, treatment)
    end, _ = receive(stack, params, mode, memory, q, actions, signs, exact)
    return ans, joint, end


def loss(stack, params, mode, batch, exact=True):
    ans, joint, end = forward(stack, params, mode, batch, exact)
    now, links, later = batch[4:]
    return (
        F.cross_entropy(ans, now)
        - (joint * links).sum((-1, -2)).mean()
        + F.cross_entropy(end, later)
    )


if __name__ == "__main__":
    params = r.parameters(1763201)
    print(
        json.dumps(
            {
                "modes": MODES,
                "shapes": [list(p.shape) for p in params],
                "elements": sum(p.numel() for p in params),
            },
            sort_keys=True,
        )
    )
