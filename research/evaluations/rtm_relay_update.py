"""Fit pre/post predictions under equal random training observations."""

import numpy as np
import torch
from rtm_relay_act import digest, normalize
from rtm_relay_bayes import choose, plan
from rtm_relay_models import Direct, Recurrent, encode, pair_prediction, vote
from rtm_relay_protocol import STEPS, seed
from rtm_relay_revision import Once, Revision, Shift, write
from rtm_relay_shift import fresh_seed

FAMILIES = {
    "once": Once,
    "direct": Direct,
    "shift": Shift,
    "fixed": Recurrent,
    "learn": Revision,
}
VARIANTS = (*FAMILIES, "mute", "misbind", "uniform", "rewire", "erase", "vote", "blend")


def train(rep, features, targets, probes, steps=STEPS):
    supplement = probes is None
    init = seed(rep, 3) if supplement else fresh_seed(rep, 4)
    sampler = seed(rep, 2) if supplement else fresh_seed(rep, 3)
    order = np.random.default_rng(sampler).integers(len(features), size=(steps, 64))
    encoded = encode(features)
    y = torch.as_tensor(targets)
    nets = {}
    snapshots = {}
    for name, cls in FAMILIES.items():
        if supplement and name != "once":
            continue
        torch.manual_seed(init)
        model = cls()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.012, foreach=False)
        trace = []
        for step, batch in enumerate(order, 1):
            x = tuple(v[batch] for v in encoded)
            prior = model(*x)
            before = pair_prediction(*prior[:2])
            idx = (torch.arange(len(batch)), y[batch, 0], y[batch, 1])
            loss = -before[idx].clamp_min(1e-12).log().mean()
            if not supplement:
                action, answer = [torch.as_tensor(v[batch]) for v in probes]
                after, _ = write(model, name, x, prior, action, answer)
                loss = (loss - after[idx].clamp_min(1e-12).log().mean()) / 2
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            if step == 1 or step % 80 == 0:
                trace.append([step, float(loss.detach())])
        nets[name] = model.eval()
        snapshots[name] = {
            "steps": steps,
            "loss": trace,
            "parameters": sum(t.numel() for t in model.parameters()),
            "weights": {k: v.tolist() for k, v in model.state_dict().items()},
        }
    return nets, snapshots


def compute(nets, mode, x):
    if mode == "vote":
        return None, vote(x[1])
    model = nets[mode] if mode in nets else nets["learn"]
    return model, model(*x, mode=mode)


def request(prior):
    w, p = [normalize(v.double().numpy()) for v in prior[:2]]
    before, joint = plan(w, p)
    value = joint.max(axis=(-1, -2)).sum(-1)
    action = (value >= value.max(axis=1, keepdims=True) - 1e-12).argmax(axis=1)
    return before, action, choose(before, joint)


def forecast(model, mode, x, prior, action, answer):
    idx = torch.as_tensor(np.flatnonzero(action >= 0))
    out = pair_prediction(*(v.double() for v in prior[:2]))
    context = tuple(v[idx] for v in x)
    w, p, s = (v[idx] for v in prior)
    if len(idx):
        updated, slots = write(
            model,
            mode,
            context,
            (w.double(), p.double(), s),
            torch.tensor(action)[idx],
            torch.tensor(answer)[idx],
        )
        out[idx] = updated
        signature = digest(slots.numpy())
    else:
        signature = None
    return normalize(out.numpy().reshape(len(action), 16)), signature


def arg(p):
    return (p >= p.max(axis=1, keepdims=True) - 1e-12).argmax(axis=1)


@torch.no_grad()
def decisions(nets, mode, events, probe):
    x = encode(events)
    main = "shift" if mode == "blend" else mode
    model, prior = compute(nets, main, x)
    before, fixed, optional = request(prior)
    prior_out = before.reshape(len(events), 16)
    if mode == "blend":
        side, sprior = compute(nets, "once", x)
        prior_out = (prior_out + request(sprior)[0].reshape(len(events), 16)) / 2
    trace = []
    fingerprints = [digest(prior[-1].numpy())]
    for index, a in enumerate((fixed, optional)):
        response = np.array(
            [probe(index, i, int(v)) if v >= 0 else -1 for i, v in enumerate(a)]
        )
        p, sign = forecast(model, main, x, prior, a, response)
        if mode == "blend":
            other, _ = forecast(side, "once", x, sprior, a, response)
            p = (p + other) / 2
        # With no observation the prior is the final prediction.
        p[a < 0] = prior_out[a < 0]
        fingerprints.append(sign)
        trace.append(np.column_stack((a, response, arg(prior_out), arg(p))))
    return np.column_stack(trace), fingerprints
