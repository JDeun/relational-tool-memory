"""Repeatable, in-process intervention on the last Qwen3 feed-forward input."""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict

import rtm_qwen3_stream as model
import rtm_retail as task
import torch
from torch.nn import functional as F


def unit(x):
    return F.normalize(x.double(), dim=1)


class Memory:
    """Episodic rows (state, change, action) and a fitted product kernel."""

    def __init__(self, old, new, labels):
        self.center = new.double().mean(0)
        self.baseline = (new.double() - old.double()).mean(0)
        self.points, self.change = self.encode(old, new)
        self.y = F.one_hot(torch.tensor(labels), 5).double()
        k, d = self.grams(old, new)
        eye = 0.1 * torch.eye(len(old), dtype=torch.float64)
        self.relation = torch.linalg.solve(k + k * d + eye, self.y)
        self.single = torch.linalg.solve(k + eye, self.y)
        self.summary = {"current": k.tolist(), "delta": d.tolist(), "labels": labels}

    def encode(self, old, new):
        return unit(new.double() - self.center), unit(
            new.double() - old.double() - self.baseline
        )

    def grams(self, old, new):
        x, d = self.encode(old, new)
        return x @ self.points.T, d @ self.change.T

    def recall(self, old, new):
        k, d = self.grams(old, new)
        full = (k + k * d) @ self.relation
        single = k @ self.single

        def residual(v):
            return 6 * (v - v.mean(1, keepdim=True))

        return residual(full), residual(single), k, d


def magnitude(x):
    return (x.double().square().mean(1, keepdim=True) + 1.0e-6).sqrt()


def external(x, layer, proj, norm):
    # Same frozen parameters. Evaluate explicitly without invoking the decoder MLP.
    g = layer.mlp
    z = x.double() / magnitude(x) * layer.post_attention_layernorm.weight.double()
    gate = z @ g.gate_proj.weight.double().T
    prod = (gate * gate.sigmoid()) * (z @ g.up_proj.weight.double().T)
    h = x.double() + prod @ g.down_proj.weight.double().T
    return (h / magnitude(h) * norm.double()) @ proj.double().T


def intervene(memory, old, new, layer, proj, norm, verify=True):
    effect, point, k, d = memory.recall(old, new)
    A = norm.double() * proj.double()
    pinv = torch.linalg.solve(A @ A.T, A)

    def write(x, score):
        return x + (magnitude(x) * (score @ pinv)).float()

    def output(x):
        return model.output(x, proj, norm)

    def finish(x):
        return model.finish(x, layer)

    base = finish(new)
    z = write(new, effect)
    live = finish(z)
    before = output(base)
    result = {
        "base": before,
        "inside": output(live),
        "reverse": output(finish(write(new, -effect))),
        "point": output(finish(write(new, point))),
        "after": output(write(base, effect)),
        "logits": before.double() + effect,
        "kernel": effect,
        "single": point,
        "nearest": memory.y[k.argmax(1)],
    }
    if verify:
        same = external(z, layer, proj, norm)
        err = (same - result["inside"].double()).abs().max().item()
        assert err < 0.001 and torch.equal(same.argmax(1), result["inside"].argmax(1))
        result["external"] = same
    info = {
        "current": k.tolist(),
        "delta": d.tolist(),
        "write_norm": (z - new).norm(dim=1).tolist(),
        "mlp_delta": ((live - z) - (base - new)).norm(dim=1).tolist(),
    }
    return result, info, z


def digest(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def tableau(scores):
    return {k: v.tolist() for k, v in scores.items()}


def experiment(tag, rep, network, smoke=False):
    if smoke:
        seeds = (task.TEST_SEED, task.TEST_SEED)
        train = task.scenes(task.TEST_SEED, 4)
        test = task.scenes(task.TEST_SEED, 4)
    else:
        seeds = task.SEEDS[rep]
        train = task.scenes(seeds[0], rep * 2)
        test = task.scenes(seeds[1], rep * 2 + 1)
    train_y = [task.targets(r, c, t < 2)[0] for r, c, t, *_ in train]
    control = task.general()
    # No evaluation labels or private status flags enter the neural methods.
    data = [p[-1] for p in train + test]
    strings = list(
        dict.fromkeys([s for pair in data for s in pair] + [q for q, _ in control])
    )
    loc = {s: i for i, s in enumerate(strings)}
    lookup = torch.tensor([[loc[s] for s in pair] for pair in data])

    def progress(i):
        if i % 7 == 6:
            print("block", i + 1, file=sys.stderr, flush=True)

    h, layer, proj, norm, lengths = model.forward(network, strings, 8, progress)
    left, right = h[lookup].unbind(1)
    n = len(train)
    memory = Memory(left[:n], right[:n], train_y)
    old, new = left[n:], right[n:]
    cached, _, prior = intervene(memory, old, old, layer, proj, norm, False)
    output, record, fresh = intervene(memory, old, new, layer, proj, norm)
    for src, states, previous in ((old, prior, cached), (new, fresh, output)):
        replay, _, rewritten = intervene(memory, old, src, layer, proj, norm, False)
        assert torch.equal(states, rewritten)
        assert all(torch.equal(replay[key], previous[key]) for key in replay)
    output["stale"] = cached["inside"]
    output["stale_base"] = cached["base"]
    rule = [task.parse_public(pair[1]) for pair in data[n:]]
    output["policy"] = F.one_hot(torch.tensor(rule), 5).double()
    prompts = h[[loc[s] for s, _ in control]]
    general, general_record, _ = intervene(
        memory, prompts, prompts, layer, proj, norm, False
    )
    assert all(torch.isfinite(q).all() for q in output.values())
    return {
        "tag": tag,
        "rep": rep,
        "weights": model.DIGEST[tag],
        "seeds": seeds,
        "input_hash": hashlib.sha256(
            json.dumps(strings, ensure_ascii=False).encode()
        ).hexdigest(),
        "lengths": lengths,
        "lookup": lookup.tolist(),
        "training": memory.summary,
        "record": record,
        "request": [asdict(v[0]) for v in test],
        "seen": [p[-1] for p in test],
        "pre": digest(prior),
        "post": digest(fresh),
        "predictions": tableau(output),
        "general": tableau(general),
        "general_record": general_record,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", choices=["06", "17"])
    parser.add_argument("rep", type=int, choices=(0, 1))
    parser.add_argument("--path")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(task.TEST_SEED)
    with torch.no_grad():
        network = model.load(args.tag, args.path)
        result = experiment(args.tag, args.rep, network, args.smoke)
        if args.smoke:
            print(
                "smoke ok",
                len(result["lengths"]),
                len(json.dumps(result, allow_nan=False)),
            )
        else:
            print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
