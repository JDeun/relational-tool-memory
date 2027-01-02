"""Seal actions before auditing. No held-out loss or score enters learning."""

import argparse
import json

import numpy as np
import torch
from failure_direct import Direct
from failure_memory import learn, predict
from failure_plan import plan
from failure_world import Ledger, exam, response, training

ARCH = ("pool", "gru")
VARIANTS = ("inside", "off", "negative", "late", "reverse_order", "expanded", "refit")


def act(joint, public, tool):
    b = len(joint)
    x = np.full(b, -1)
    y = np.full(b, -1)
    trace = np.full((b, 3), -1)
    live = np.arange(b)
    for t in range(3):
        if not len(live):
            break
        code = plan(joint[live], public.n[live], public.costs[live], x[live], y[live])
        trace[live, t] = code
        probe = code >= 3
        live = live[probe]
        test = code[probe]
        if len(live):
            result = tool(live, test)
            for k, obs in ((3, x), (4, y)):
                idx = live[test == k]
                assert (obs[idx] < 0).all()
                obs[idx] = result[test == k]
    assert not len(live)
    return {"joint": joint.tolist(), "trace": trace.tolist()}


def record(public, tool, infer):
    def evaluate(history):
        joint, weight = infer(history, public.query)
        entry = act(joint, public, tool)
        if weight is not None:
            entry["attention"] = weight.tolist()
        return entry

    clean = evaluate(public.past)
    events = Ledger(public)
    clean["edit"] = evaluate(events.materialize())
    events.revoke(1)
    clean["undo"] = evaluate(events.materialize())
    events.apply_again(1)
    clean["redo"] = evaluate(events.materialize())
    return clean


def neural(model, mode, emission):
    def infer(past, query):
        p, w = predict(model, mode, past, query)
        return p[:, :, None, None] * emission, w

    return infer


def run(split):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = training(split)
    baseline = Direct(data[0])
    nets = {(a, m): learn(data, split, a, m) for a in ARCH for m in ("inside", "late")}
    # Only after fitting create the evaluation environments.
    e = exam(split)
    p = e.public
    methods = {"direct": record(p, e.tool, lambda h, q: (baseline.predict(h, q), None))}
    for arch in ARCH:
        for mode in VARIANTS:
            model = nets[arch, "late" if mode == "refit" else "inside"]
            infer = neural(
                model, "late" if mode == "refit" else mode, baseline.emission
            )
            methods[arch + "_" + mode] = record(p, e.tool, infer)
    # Reference and counterfactuals are appended only for independent scoring.
    methods["oracle"] = act(e.oracle, p, e.tool)
    return {
        "split": split,
        "group": e.group.tolist(),
        "past": p.past.tolist(),
        "query": p.query.tolist(),
        "truth": e.cause.tolist(),
        "replies": response(e.cause, e.error).tolist(),
        "pair": e.pair.tolist(),
        "oracle": e.oracle.tolist(),
        "costs": p.costs.tolist(),
        "n": p.n.tolist(),
        "methods": methods,
        "emission": baseline.emission.tolist(),
        "edited_slot": Ledger(p).position.tolist(),
        "speeds": {
            a + "_" + m: torch.sigmoid(net.speed).detach().tolist()
            for (a, m), net in nets.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["a", "b"])
    print(
        json.dumps(
            run(parser.parse_args().split),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
