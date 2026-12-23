"""R9199. Cost of changing the evidence after a report has been read."""

import platform
import sys
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaylater_data as d
from rtm_repair_memodaytenantflip_policy import direction

REG = "1769f549170b571b13777249ec6e226e49fe86a4"
ARMS = ("full", "partial", "direct20", "direct17")
NAMES = ("measure", "score", "verify")


def file(n, label):
    if n not in range(9199, 9202) or label != NAMES[n - 9199]:
        raise ValueError("Unknown revision timing stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayrevisioncost-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9199]), d.PINS[n])


def schedule(bank):
    rng = np.random.default_rng(919901)
    clean, bad, _ = direction(bank)[:, 0, ::2]
    labels = d.labels()
    conflict = labels[..., 0] != labels[..., 1]
    slots, pairs = [], []
    for start in (0, 16):
        changed = np.flatnonzero((clean != bad)[start : start + 16]) + start
        if len(changed) != 8:
            raise ValueError("Unbalanced damaged subset")
        for i, j in enumerate(rng.permutation(changed)):
            slot = 2 * j + i % 2
            slots.append(slot)
            pairs.append(
                rng.choice(np.flatnonzero(conflict[slot] == bool((i // 2) % 2)))
            )
    return (
        np.asarray(slots),
        np.asarray(pairs),
        (np.arange(16)[:, None] + [0, 1, 3, 2]) % 4,
    )


def storage(*groups):
    """Count unique underlying tensor storage. Include retained views and inputs."""
    import torch

    seen = set()

    def visit(obj):
        if isinstance(obj, torch.Tensor):
            s = obj.untyped_storage()
            if s.data_ptr() not in seen:
                seen.add(s.data_ptr())
                return s.nbytes()
        if isinstance(obj, dict):
            return visit(tuple(obj.values()))
        if isinstance(obj, (list, tuple)):
            return sum(visit(a) for a in obj)
        return 0

    return [visit(g) for g in groups]


class Finish(Exception):
    """Stop when the next decoder block would start."""


def forward(net, ids, cache, depth):
    out = []

    def end(module, args):
        out.append(args[0][0, -1].clone())
        raise Finish

    with net.layers[depth].register_forward_pre_hook(end):
        try:
            net(input_ids=ids, past_key_values=cache, use_cache=True)
        except Finish:
            pass
    if len(out) != 1:
        raise ValueError("Missing layer")
    return out[0]


class Session:
    """One tenant, immutable text, mutable binding. Every read forks the cache."""

    def __init__(self, net, tok, bank, heads, arm, slot, pair):
        import torch
        from rtm_repair_memodaylater_layer import LaterMemory, prompt

        self.net = net
        self.arm = arm
        self.depth = 17 if arm == 3 else 20
        self.mem = LaterMemory()
        self.mem.update(
            torch.from_numpy(bank["left"]), torch.from_numpy(bank["right"][0])
        )
        keys = ("internal20",) if arm < 2 else tuple(ARMS[arm] + k for k in "AB")
        self.heads = [
            tuple(
                torch.from_numpy(heads[key + "_" + k])
                for k in ("loc", "sd", "w", "bias")
            )
            for key in keys
        ]
        self.slot = int(slot)
        p, s, a, b = prompt(
            tok, slot, bank["questions"][slot], bank["reports"][slot, pair]
        )
        self.prefix = torch.tensor([p])
        self.suffix = torch.tensor([s])
        self.pos = tuple(torch.tensor([int(i)]) for i in (0, a, b, len(p) - 1, slot))
        self.saved = {}
        self.build()

    def shift(self, x):
        return self.mem.shift(x, *self.pos, 0)

    def build(self):
        from transformers import DynamicCache

        self.cache = DynamicCache(config=self.net.config)

        def update(module, args, out):
            if self.arm == 1:
                self.saved["x"] = out
            return self.shift(out)

        def before(i):
            def record(module, args, kw):
                self.saved[i] = {k: v for k, v in kw.items() if k != "past_key_values"}

            return record

        with ExitStack() as stack:
            if self.arm < 2:
                stack.enter_context(self.net.layers[16].register_forward_hook(update))
            if self.arm == 1:
                for i in range(17, 20):
                    stack.enter_context(
                        self.net.layers[i].register_forward_pre_hook(
                            before(i), with_kwargs=True
                        )
                    )
            forward(self.net, self.prefix, self.cache, self.depth)

    def revise(self, bank, phase):
        import torch
        from transformers import DynamicCache

        self.mem.update(
            torch.from_numpy(bank["left"]), torch.from_numpy(bank["right"][phase])
        )
        if self.arm == 0:
            self.build()
        if self.arm == 1:
            # The first seventeen layers only saw the unchanged report.
            new = DynamicCache(config=self.net.config)
            self.cache.layers[17:20] = new.layers[17:20]
            x = self.shift(self.saved["x"])
            for i in range(17, 20):
                x = self.net.layers[i](x, past_key_values=self.cache, **self.saved[i])

    def answer(self, copy):
        h = forward(self.net, self.suffix, copy, self.depth)
        if copy.get_seq_length(15) != self.prefix.shape[-1] + self.suffix.shape[-1]:
            raise ValueError("Wrong continuation length")
        which = int(self.arm >= 2 and self.mem.relation[0, self.slot].item() < 0)
        mu, sd, w, b = self.heads[which]
        i = self.slot % 2
        score = (((h.double() - mu[i]) / sd[i]) * w[i]).sum() + b[i]
        return score.item(), bool(score > 0)

    def footprint(self):
        from rtm_prefix_cache import tensors

        entries = tensors(self.cache)
        if {k[0] for k in entries} != set(
            range(self.depth)
        ) or self.cache.get_seq_length(15) != self.prefix.shape[-1]:
            raise ValueError("Unexpected layer or length in prefix")
        return storage(
            entries,
            self.saved,
            (self.heads, list(self.mem.buffers()), self.pos, self.prefix, self.suffix),
        )


def clocks():
    return np.array([perf_counter_ns(), process_time_ns()], np.int64)


def timed(net, tok, bank, heads, arm, slot, pair):
    durations = np.zeros((4, 3, 2), np.int64)
    scores = np.empty(4)
    decisions = np.empty(4, bool)
    sizes = []
    for t in range(4):
        start = clocks()
        if t == 0:
            sess = Session(net, tok, bank, heads, arm, slot, pair)
        elif t >= 2:
            sess.revise(bank, t - 1)
        ready = clocks() if t != 1 else start
        fork = deepcopy(sess.cache)
        copied = clocks()
        scores[t], decisions[t] = sess.answer(fork)
        del fork
        durations[t] = np.diff([start, ready, copied, clocks()], axis=0)
        sizes.append(sess.footprint())
    if not np.array_equal(decisions, scores > 0):
        raise ValueError("Decision mismatch")
    return (
        durations,
        scores,
        np.max(sizes, axis=0),
        [sess.prefix.numel(), sess.suffix.numel()],
    )


def measure(path):
    import qwen35_checkpoint as q
    import torch
    from rtm_repair_memodayquerycost_measure import peak

    torch.set_num_threads(4)
    bank = d.read(9192)
    heads = d.read(9194)
    slots, pairs, order = schedule(bank)
    net, tok = q.load_checkpoint(path)
    model = net.model.language_model
    versions = [p._version for p in net.parameters()]
    durations = np.empty((16, 4, 4, 3, 2), np.int64)
    scores = np.empty((16, 4, 4))
    sizes = np.empty((16, 4, 3), np.int64)
    tokens = np.empty((16, 4, 2), np.int64)
    with torch.no_grad():
        warm = dict(
            bank, questions=bank["train_questions"], reports=bank["train_reports"]
        )
        for arm in range(4):
            timed(model, tok, warm, heads, arm, slots[0], 0)
        print("Warmup complete", flush=True)
        start = perf_counter_ns()
        for i, arms in enumerate(order):
            for j in arms:
                durations[i, j], scores[i, j], sizes[i, j], tokens[i, j] = timed(
                    model, tok, bank, heads, j, slots[i], pairs[i]
                )
            print(
                "Measured",
                i + 1,
                round((perf_counter_ns() - start) / 1e9, 1),
                "s",
                flush=True,
            )
    if (
        versions != [p._version for p in net.parameters()]
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Changed parameters or invalid scores")
    return {
        "run": 9199,
        "registration": REG,
        "sources": [d.PINS[k] for k in (9192, 9194)],
        "revision": q.REVISION,
        "threads": 4,
        "torch": str(torch.__version__),
        "system": platform.system(),
        "machine": platform.machine(),
        "seed": 919901,
        "arms": ARMS,
        "layout": "Nanoseconds by policy, path, request (initial/repeat/damaged/restored), step (setup or update, copy, read). Wall and process CPU. Maximum retained bytes per component (prefix cache, additional restart state, readers plus evidence and token inputs), excluding transient forks. Single shared process peak RSS in bytes. Prefix and question token lengths.",
    }, {
        "slots": slots,
        "pairs": pairs,
        "order": order,
        "wall": durations[..., 0],
        "cpu": durations[..., 1],
        "scores": scores,
        "bytes": sizes,
        "tokens": tokens,
        "peak": np.asarray(peak()),
    }


if __name__ == "__main__":
    path, dest = map(Path, sys.argv[1:])
    out = dest / file(9199, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    io.save(out, *measure(path))
