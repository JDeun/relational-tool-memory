"""TARRAGON replays marker corrections in fresh synthetic MINT events."""

import json
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path
from random import Random

import rtm_repair_memodaydory_anise as a
import rtm_repair_memodaydory_mint as mint
import torch

PRIORS = ("1/4", "3/8", "5/8", "3/4")
ERRORS = 128
CONTROLS = 8


class Replies:
    """One sealed event. Replays of a chosen action reuse its first response."""

    def __init__(self, trial):
        self._trial = trial
        self.opened = {}

    def read(self, action):
        if not 1 <= action <= 6:
            raise ValueError("Only a selected call can reveal a response")
        if action not in self.opened:
            self.opened[action] = self._trial[4 + action]
        return self.opened[action]


def draw(device, q):
    """Condition on marker errors, retaining a separate unedited control group."""
    rng = Random(f"tarragon/1764201/{device}/{q}")
    hw, p = mint.wiring(device), Fraction(q)
    errors, controls = [], []
    while len(errors) < ERRORS or len(controls) < CONTROLS:
        x, y = rng.choice(mint.SIGNS), rng.choice(mint.SIGNS)
        link = 1 if rng.randrange(p.denominator) < p.numerator else -1
        trial = mint.trial(rng, hw, x, y, link)
        case = (tuple(trial[:5]), link, Replies(trial))
        if trial[4] != link:
            if len(errors) < ERRORS:
                errors.append(case)
        elif len(controls) < CONTROLS:
            controls.append(case)
    return errors + controls


def pick(values):
    near = values >= values.amax(-1, keepdim=True) - 1e-12
    return near.long().argmax(-1)


def _record(state):
    """Include every layer's tail and recurrent state, edit and query."""
    if state.site != 2 or state.vector is not None:
        raise AssertionError("Expected a layer-2 matrix write")
    tensors = [t for cache in state.caches for t in cache]
    tensors.extend((state.edited, state.query))
    return torch.cat([v.flatten(1) for v in tensors], dim=1)


def _subset(memory, idx):
    state, hidden = memory
    caches = tuple(type(c)(c.tail[idx], c.state[idx]) for c in state.caches)
    return state._replace(
        caches=caches, edited=state.edited[idx], query=state.query[idx]
    ), hidden[idx]


@torch.no_grad()
def replay(stack, params, q, policy, histories, replies):
    # observe starts from empty memory on every invocation. Only the history
    # and public prior enter the network before a call has been selected.
    z = torch.tensor(histories, dtype=a.DT)
    prior = torch.full((len(z),), float(Fraction(q)), dtype=a.DT)
    now, joint, memory = a.observe(stack, params, "mid", z, prior, exact=False)
    stop = now.softmax(-1)
    calls = joint.exp().amax(-1).sum(-1) - 1 / 64
    scores = torch.cat((stop.amax(-1, keepdim=True), calls), dim=1)
    action = pick(scores)
    choices = torch.stack((action, pick(calls) + 1, pick(stop)), dim=1)
    frozen = [policy[h] for h in histories]
    if choices.tolist() != [row[:3] for row in frozen]:
        raise AssertionError("Pre-response decisions differ from SUMAC")

    pre = _record(memory[0])
    post, final = pre.clone(), now.clone()
    idx = action.nonzero().flatten()
    response = torch.zeros_like(action)
    if len(idx):
        response[idx] = torch.tensor(
            [replies[i].read(action[i].item()) for i in idx.tolist()]
        )
        # Keep the same matrix shape and row positions across replays. Packing
        # fewer calls can change floating-point rounding even in untouched rows.
        # Pad with a complete already-selected row, never a stop's hidden reply.
        slots = torch.where(action != 0, torch.arange(len(action)), idx[0])
        logits, state = a.receive(
            stack,
            params,
            "mid",
            _subset(memory, slots),
            prior[slots],
            action[slots] - 1,
            (response[slots] + 1) // 2,
            exact=False,
        )
        post[idx], final[idx] = _record(state)[idx], logits[idx]
    answer = pick(final.softmax(-1))
    for i, act in enumerate(action.tolist()):
        column = 2 if not act else 3 + 2 * (act - 1) + int(response[i] > 0)
        if answer[i].item() != frozen[i][column]:
            raise AssertionError("Selected answer differs from SUMAC")
    return {
        "pre": pre,
        "hidden": memory[1],
        "now": now,
        "joint": joint,
        "scores": scores,
        "action": action,
        "response": response,
        "post": post,
        "final": final,
        "answer": answer,
    }


def _require_same(reference, replayed, phase, rows=slice(None)):
    for field in reference:
        if not torch.equal(reference[field][rows], replayed[field][rows]):
            raise AssertionError(f"{phase} changed {field}")


def audit(stack, params, q, policy, cases):
    histories, links, replies = zip(*cases, strict=True)
    corrected = [(*h[:4], link) for h, link in zip(histories, links, strict=True)]
    control = torch.tensor([x == y for x, y in zip(histories, corrected, strict=True)])

    def run(visible):
        return replay(stack, params, q, policy, visible, replies)

    before, after = run(histories), run(corrected)
    _require_same(before, after, "unrelated row", control)
    _require_same(before, run(histories), "undo")
    _require_same(after, run(corrected), "redo")
    old, new = before["action"], after["action"]
    for i, event in enumerate(replies):
        if set(event.opened) != {old[i].item(), new[i].item()} - {0}:
            raise AssertionError("Unexpected response access")

    def count(mask):
        return (mask & ~control).sum().item()

    return {
        "corrected": (~control).sum().item(),
        "controls": control.sum().item(),
        "action_changed": count(old != new),
        "answer_changed": count(before["answer"] != after["answer"]),
        "calls_before": count(old != 0),
        "calls_after": count(new != 0),
        "same_call_reused": count((old == new) & (new != 0)),
        "distinct_replies": count(old != 0) + count((new != old) & (new != 0)),
    }


def report(pepper, sumac):
    a.r.a.t.setup()
    policies = {
        (s["device"], s["q"]): dict(
            zip(product(mint.SIGNS, repeat=5), s["policies"]["mid"], strict=True)
        )
        for s in sumac
    }
    models = {m["device"]: m for m in pepper}
    conditions = []
    totals = {}
    for device in mint.SEEDS:
        model = models[device]
        stack = a.r.a.t.make(model["seed"])
        params = [torch.tensor(p, dtype=a.DT) for p in model["models"]["mid"]["params"]]
        for q in PRIORS:
            counts = audit(stack, params, q, policies[device, q], draw(device, q))
            conditions.append({"device": device, "q": q, **counts})
            for key, value in counts.items():
                totals[key] = totals.get(key, 0) + value
    return {
        "mode": "mid",
        "undo_exact": True,
        "redo_exact": True,
        "controls_exact": True,
        "conditions": conditions,
        "totals": totals,
    }


if __name__ == "__main__":
    trained = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    frozen = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    print(json.dumps(report(trained, frozen), sort_keys=True, allow_nan=False))
