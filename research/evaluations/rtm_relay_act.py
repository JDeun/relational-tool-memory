"""Mixture planning and response selection. No truth arrays here."""

import hashlib

import numpy as np
import torch
from rtm_relay_bayes import choose, plan
from rtm_relay_models import EvidenceWrite, encode, vote
from rtm_relay_protocol import COST


def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def normalize(arr):
    assert np.isfinite(arr).all() and np.all(arr >= 0) and np.all(arr.sum(-1) > 0)
    return arr / arr.sum(-1, keepdims=True)


@torch.no_grad()
def beliefs(nets, events, mode):
    x = encode(events)
    if mode == "vote":
        w, p, s = vote(x[1])
    else:
        key = mode if mode in nets else "recurrent"
        w, p, s = nets[key](*x, mode=mode)
    weights, probs = [normalize(a.double().numpy()) for a in (w, p)]
    return weights, probs, s.numpy()


def rollout(belief, optional, call, partner=None, memory=None, checks=None):
    before, joint = belief
    if optional:
        action = choose(before, joint, COST)
    else:
        score = joint.max(axis=(-1, -2)).sum(-1)
        action = (score >= score.max(axis=1, keepdims=True) - 1e-12).argmax(axis=1)
    received = np.array(
        [call(i, int(a)) if a >= 0 else -1 for i, a in enumerate(action)]
    )

    def posterior(dist):
        start, after = dist
        out = start.copy()
        i = np.where(action >= 0)[0]
        out[i] = after[i, action[i], received[i]]
        return normalize(out.reshape(len(out), -1))

    final = posterior(belief)
    if memory is not None:
        out, post = EvidenceWrite()(
            *(torch.from_numpy(v) for v in (*memory, action, received))
        )
        internal = out.numpy().reshape(len(out), 16)
        assert np.allclose(internal, final, rtol=1e-9, atol=1e-11)
        if checks is not None:
            checks.append(digest(post.numpy()))
        final = internal
    if partner is not None:
        final = (final + posterior(partner)) / 2
        before = (before + partner[0]) / 2
    raw = before.reshape(len(before), 16)

    def top(matrix):
        return (matrix >= matrix.max(axis=1, keepdims=True) - 1e-12).argmax(axis=1)

    return np.column_stack((action, received, top(raw), top(final)))


def infer(nets, events, mode):
    w, p, s = beliefs(nets, events, mode)
    return plan(w, p), s, (w, p)
