"""Blind single-observation trials with a shared input-only Qwen prefix."""

import hashlib
import json
import sys
from importlib.metadata import version

import numpy as np
import rtm_qwen3_stream as stream
import torch
from rtm_string_choice import choose, predict, values
from rtm_string_memory import BlockMemory, Tokens
from rtm_string_protocol import DATA, MODES, episodes, prompt
from rtm_string_search import atoms, enumerate_rules, likelihood, nearby


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def evaluate(memory, rows, n, observed, tool):
    # No episode index, target labels or latent programs are available to the learner.
    primitive = atoms(rows)
    initial, prior, count = enumerate_rules(rows, observed, primitive)
    past = list(enumerate(observed))
    predictions = [tuple(v[n:]) for v in initial]
    ledger = {}
    metrics = {}
    scores = {}
    for mode in ("memory", "off", "reverse", "post", "outside", "base"):
        change, state = memory.scores(mode, past, initial)
        weight = likelihood(np.array(prior) + change)
        scores[mode] = weight, state, choose(predictions, weight)
    after = {}
    for name in MODES:
        mode = {
            "no_probe": "memory",
            "matched": "off",
            "retrieval": "off",
            "fixed_query": "memory",
            "no_write": "memory",
            "first": "memory",
        }.get(name, name)
        weight, state, action = scores[mode]
        before = predict(predictions, weight)
        if name == "retrieval":
            before = nearby(rows, observed)
        if name == "matched":
            action = scores["memory"][2]
        if name == "fixed_query":
            action = scores["off"][2]
        if name == "first":
            action = 0
        if name == "no_probe":
            action = -1
        baseline, gain = values(predictions, weight)
        oracle = tool()
        if action == -1:
            result = before
            post = state
            reply = None
            supported = None
        else:
            reply = oracle(action)
            latest = n + action, reply
            supported = any(v[action] == reply for v in predictions)
            if action not in after:
                fresh, base, size = enumerate_rules(rows, observed, primitive, latest)
                metrics[str(action)] = {
                    "size": size,
                    "outputs": [v[-2:] for v in fresh],
                }
                after[action] = fresh, base, reply
            fresh, base, seen = after[action]
            assert seen == reply
            extra = past if name == "no_write" else past + [latest]
            change, post = memory.scores(mode, extra, fresh)
            result = predict(fresh, likelihood(np.array(base) + change))
            if name == "retrieval":
                result = nearby(rows, observed, latest)
        assert oracle.used == (action >= 0)
        ledger[name] = {
            "before": before,
            "after": result,
            "action": action,
            "reply": reply,
            "old_support": supported,
            "value_before": baseline,
            "values": gain,
            "prior": state,
            "post": post,
        }
    return {
        "raw": count,
        "retained": predictions,
        "metrics": metrics,
        "decisions": ledger,
    }


@torch.no_grad()
def run(tag):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    tasks = episodes()
    model = stream.load(tag)
    states, layer, _, norm, lengths = stream.forward(
        model, [prompt(row) for t in tasks for row in t.rows]
    )
    _, tok, tensors = model
    start = 0
    jobs = []
    for t in tasks:
        end = start + len(t.rows)
        jobs.append((t, states[start:end], lengths[start:end]))
        start = end
    assert start == len(lengths)
    items = [{"lengths": l, "events": [], "replay": []} for _, _, l in jobs]
    for turn in range(4):
        # Reorder other episodes on replay, rebuilding slots from the original evidence.
        order = list(range(len(jobs)))
        if turn >= 2:
            order.reverse()
        for j in order:
            episode, x, _ = jobs[j]
            memory = BlockMemory(x, layer, norm, Tokens(tok, tensors["output.weight"]))
            observed = episode.dirty if turn % 2 == 0 else episode.clean
            report = evaluate(memory, episode.rows, episode.n, observed, episode.tool)
            if turn < 2:
                items[j]["events"].append(report)
            items[j]["replay"].append(digest(report))
    return {
        "tag": tag,
        "weights": stream.DIGEST[tag],
        "dim": model[0].hidden_size,
        "manifest": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "runs": items,
        "versions": {k: version(k) for k in ("torch", "gguf", "transformers", "numpy")},
    }


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), allow_nan=False, sort_keys=True))
