"""Fit on one bucket and emit only anonymous candidate positions for grading."""

import json
import sys

import numpy as np
import rtm_hop_features as features
import rtm_hop_memory as memory
import torch
from rtm_hop_links import allocate, tasks, view
from rtm_hop_source import read_sources
from rtm_qwen3_stream import DIGEST


def flat(batch):
    return [entry for pair in batch for entry in pair]


def transform(events, mode):
    if mode == "masked":
        return [
            {
                **x,
                "producer": view(x["producer"], True),
                "options": [view(t, True) for t in x["options"]],
            }
            for x in events
        ]
    if mode == "hidden":
        return [{**x, "observed": ""} for x in events]
    if mode == "reordered":
        return [{**x, "options": x["options"][::-1]} for x in events]
    if mode != "normal":
        raise ValueError(mode)
    return events


def fit_linear(x, z, mask, labels, seed):
    torch.manual_seed(seed)
    read = torch.nn.Linear(32, 1, dtype=torch.float64)
    opt = torch.optim.Adam(read.parameters(), lr=0.01, weight_decay=0.01)
    h = torch.tensor(np.concatenate((x, z), axis=2))
    losses = []
    for _ in range(120):
        logits = read(h).squeeze(-1).masked_fill(~torch.tensor(mask), -torch.inf)
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor(labels))
        if not torch.isfinite(loss):
            raise ValueError("diverged")
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return read.eval().requires_grad_(False), losses


def pick(scores):
    if not np.isfinite(scores).all():
        raise ValueError("invalid score")
    return np.round(scores, 8).argmax(1)


def train(batch, embed, seed):
    events, answers, groups = zip(*flat(batch), strict=True)
    x, valid, _, roles = features.arrays(events, embed)
    bank = features.Bank(roles, valid, answers, groups)
    z = bank.read(roles, valid, exclude=groups)
    models = {}
    losses = {}
    for mode in ("inside", "late", "removed"):
        models[mode], log = memory.fit(x, z, valid, answers, seed, mode)
        losses[mode] = [log[0], log[-1]]
    linear, log = fit_linear(x, z, valid, answers, seed)
    losses["linear"] = [log[0], log[-1]]
    return bank, models, linear, losses


def from_bank(models, linear, x, z, valid, direct):
    scores = dict(direct)
    scores["prior"] = features.direct_bank(z, valid)
    for name, model in models.items():
        scores[name] = memory.predict(model, x, z, valid)
    with torch.no_grad():
        u = linear(torch.tensor(np.concatenate((x, z), axis=2))).squeeze(-1).numpy()
        scores["linear"] = np.where(valid, u, -1e6)
    for key in ("erase", "reverse"):
        scores[key] = memory.predict(models["inside"], x, z, valid, key)
    ref = memory.reference(models["inside"], x, z, valid)
    error = float(np.max(np.abs(ref - scores["inside"])))
    if error > 1e-8 or not np.array_equal(pick(ref), pick(scores["inside"])):
        raise ValueError("external equivalent disagrees")
    return scores, error


def examine(events, embed, bank, models, linear):
    trials = {}
    max_error = 0.0
    for mode in ("normal", "reordered", "masked", "hidden"):
        visible = transform(events, mode)
        x, mask, direct, roles = features.arrays(visible, embed)
        z = bank.read(roles, mask)
        scores, error = from_bank(models, linear, x, z, mask, direct)
        max_error = max(max_error, error)
        choices = {}
        for key, value in scores.items():
            ids = pick(value)
            assert mask[np.arange(len(ids)), ids].all()
            if mode == "reordered":
                ids = mask.sum(1) - 1 - ids
            choices[key] = ids.tolist()
        trials[mode] = choices
        if mode == "normal":
            prev = {}
            for action, bad in (
                ("bad", True),
                ("correct", False),
                ("revoke", True),
                ("redo", False),
            ):
                state = bank.read(roles, mask, wrong=bad)
                predicted, error = from_bank(models, linear, x, state, mask, direct)
                max_error = max(max_error, error)
                prior = prev.get(bad)
                if prior is not None:
                    assert prior[0].tobytes() == state.tobytes()
                    assert all(
                        prior[1][k].tobytes() == v.tobytes()
                        for k, v in predicted.items()
                    )
                if not bad:
                    assert z.tobytes() == state.tobytes()
                    assert all(
                        v.tobytes() == scores[k].tobytes() for k, v in predicted.items()
                    )
                prev[bad] = (state, predicted)
                if action == "bad":
                    trials[action] = {k: pick(v).tolist() for k, v in predicted.items()}
            assert trials["bad"]["removed"] == trials["normal"]["removed"]
    return {"choices": trials, "outside_max": max_error, "restored": True}


def one(tag, embed, training, visible, j):
    bank, models, linear, loss = train(training, embed, 508102001 + j)
    results = examine(visible, embed, bank, models, linear)
    return dict(tag=tag, embedding_sha=DIGEST[tag], loss_endpoints=loss, **results)


def trial(p, q, j):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if j not in (0, 1):
        raise ValueError(j)
    buckets = allocate(*read_sources(p, q))
    training = tasks(buckets[2 + j], 508103001 + j)
    # Discard collection metadata and labels at the boundary for every held-out decision.
    visible = [item[0] for item in flat(tasks(buckets[j], 508104001 + j))]
    del buckets
    out = {}
    for tag in ("06", "17"):
        embed = features.encoder(tag)
        out[tag] = one(tag, embed, training, visible, j)
        embed.cache_clear()
        del embed
    return {"repeat": j, "runs": out}


if __name__ == "__main__":
    print(
        json.dumps(
            trial(sys.argv[1], sys.argv[2], int(sys.argv[3])),
            sort_keys=True,
            allow_nan=False,
            indent=2,
        )
    )
