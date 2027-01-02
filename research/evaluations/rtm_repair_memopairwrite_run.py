"""R8123–24. Move paired comparison into the writer before the frozen decoder."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memopairwrite_data as p
import torch
from rtm_repair_memoquotaact_run import general, run
from rtm_repair_memoquotaseed_run import fingerprint
from rtm_repair_memotopic_features import similarities
from rtm_repair_memotopic_layer import Memory as Base
from rtm_repair_memotopic_run import encode, evidence, field
from torch.nn import functional as F

TRAIN = ("slot", "single", "external")


class Memory(Base):
    def __init__(self, width, paired=True):
        super().__init__(width)
        self.paired = paired

    def relation(self, x):
        delta = x[:, 8:14]
        if self.paired:
            delta = (delta - x[:, 14:20]) / 2
        return super().relation(torch.cat([x[:, :8], delta], 1))

    def forward(self, x, drop=None):
        if x.ndim != 2 or x.shape[1] != 20 or drop not in (None, "joint", "individual"):
            raise ValueError("Expected two records and paired request contrasts")
        joint = torch.cat([x[:, :4], self.relation(x)[:, None]], 1)
        left, right = self.pairs
        channels = (
            x[:, [0, 3]],
            x[:, 4:6],
            x[:, 6:8],
            torch.cat([joint, joint[:, left] * joint[:, right]], 1),
        )
        values = torch.stack(
            [
                b(a(z).tanh()).tanh()
                for a, b, z in zip(self.encode, self.write, channels, strict=True)
            ],
            1,
        )
        if drop is not None:
            mask = torch.arange(4, device=x.device) == 3
            values = values.masked_fill(
                (mask if drop == "joint" else ~mask)[None, :, None], 0
            )
        return values


def prompts(tok, v, part):
    raw = {
        k: v[k][part]
        for k in ("keys", "cards", "query", "transport", "site", "preferred")
    }
    q = raw["query"]
    mate = np.arange(len(q)) ^ 1
    if (
        not (raw["cards"][mate] == raw["cards"]).all()
        or not (raw["keys"][mate] == raw["keys"]).all()
    ):
        raise ValueError("Mismatched context")
    raw["query"] = np.array(
        [
            f"{a}\nOther request: {b}\nEach service has one request. Answer the first."
            for a, b in zip(q, q[mate], strict=True)
        ]
    )
    return encode(tok, raw)


def flip(e):
    # Persist the edit across the actual inference, then undo in place.
    t = e["tokens"]
    row = torch.arange(len(t), device=t.device)
    pos = e["pastPos"]
    z = e["features"]
    old = (z[:, 0] > 0).long()
    if not torch.equal(t[row, :, pos], e["bits"][old, None].expand(-1, 3)):
        raise ValueError("Past token disagreement")
    t[row, :, pos] = e["bits"][1 - old, None]
    z[:, 0].neg_()


def fit(net, mem, block, e, train, steps, arm):
    opt = torch.optim.AdamW(mem.parameters(), lr=0.02, weight_decay=0)
    trace = []
    for j, ix in enumerate(steps):
        if (ix >= len(train)).any() or (ix < 0).any():
            raise ValueError("Non-training row")
        opt.zero_grad(set_to_none=True)
        logits = field(
            net,
            mem,
            block,
            e,
            ix,
            "external" if arm == "external" else "slot",
            e["lane"][ix],
        )
        loss = F.cross_entropy(logits[:, 5:7], train[ix] - 6)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            mem.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        trace.append([loss.item(), norm.item()])
        if (j + 1) % 16 == 0:
            print(arm, j + 1, flush=True)
    return np.asarray(trace)


@torch.no_grad()
def evaluate(net, mems, block, e):
    n = len(e["tokens"])
    table = np.empty((n, len(p.ARMS), 8), np.float32)
    elapsed = []
    for a, arm in enumerate(p.ARMS):
        start = perf_counter()
        mem = mems.get(arm, mems["slot"])
        if arm in ("flipPast", "restore"):
            flip(e)
        path = "slot" if arm in ("single", "flipPast", "restore") else arm
        for i in range(0, n, 16):
            ix = torch.arange(i, min(n, i + 16), device=e["tokens"].device)
            table[i : i + 16, a] = (
                field(net, mem, block, e, ix, path, e["lane"][ix]).cpu().numpy()
            )
        elapsed.append(perf_counter() - start)
        print("evaluated", arm, flush=True)
    return table, np.asarray(elapsed)


@torch.no_grad()
def selector(net, tok, v, n, device):
    cards = v["cards"][n:]
    query = v["query"][n:]
    # Unique text tuples only. No access to approval bits, order indices or labels.
    texts = [
        f"Service 1: {a}\nService 2: {b}\nRequest: {q}\nWhich service is requested, excluding any declined action? Reply with 1 or 2.\nAnswer:"
        for (a, b), q in zip(cards, query, strict=True)
    ]
    ids = torch.as_tensor(
        [tok(s, add_special_tokens=False).input_ids[0] for s in ("1", "2")],
        device=device,
    )
    words, idx = np.unique(texts, return_inverse=True)
    rows = [tok(str(t), add_special_tokens=True).input_ids for t in words]
    scores = np.empty((len(words), 2), np.float32)
    for size in sorted(set(map(len, rows))):
        group = [i for i, a in enumerate(rows) if len(a) == size]
        for j in range(0, len(group), 16):
            ix = group[j : j + 16]
            x = torch.tensor([rows[i] for i in ix], device=device)
            scores[ix] = (
                net(input_ids=x, use_cache=False, logits_to_keep=1)
                .logits[:, -1]
                .index_select(1, ids)
                .float()
                .cpu()
                .numpy()
            )
    return scores[idx], np.array(len(words))


def collect(net, tok, view, device, memory_type, placement, *, seed):
    start = perf_counter()
    before = general(net, tok, view["general"], device)
    n = len(view["train"])
    sim = similarities(net, tok, view, device)
    x, scale = evidence(view["keys"], sim, n)
    x = np.column_stack((x, x[np.arange(len(x)) ^ 1, 8:]))
    out = {}
    parts = []
    for name, part in (("north", slice(0, n)), ("south", slice(n, None))):
        data = prompts(tok, view, part)
        out.update({name + "_" + k: a for k, a in data.items()})
        parts.append(
            {
                k: torch.tensor(a, device=device)
                for k, a in dict(
                    **data, features=x[part], lane=view["keys"][part, 3]
                ).items()
            }
        )
    train = torch.tensor(view["train"], device=device)
    steps = torch.tensor(view["steps"], device=device)
    layers = net.model.language_model.layers
    block = layers[len(layers) // 3]
    prep = perf_counter() - start
    print(
        "shared inputs", parts[0]["tokens"].shape, parts[1]["tokens"].shape, flush=True
    )
    mems = {}
    hashes = []
    traces = []
    times = []
    for arm in TRAIN:
        torch.manual_seed(seed)
        mem = memory_type(net.lm_head.weight.shape[1], paired=arm != "single")
        hashes.append(fingerprint(mem))
        if not mems:
            for name, w in mem.state_dict().items():
                out["init_" + name] = w.detach().cpu().numpy().copy()
        mem.to(device)
        start = perf_counter()
        traces.append(fit(net, mem, block, parts[0], train, steps, arm))
        times.append(perf_counter() - start)
        mems[arm] = mem.eval()
        for name, w in mem.state_dict().items():
            out[arm + "_" + name] = w.detach().cpu().numpy().copy()
    for h in hashes[1:]:
        np.testing.assert_array_equal(hashes[0], h)
    logits, seconds = evaluate(net, mems, block, parts[1])
    np.testing.assert_array_equal(out["south_tokens"], parts[1]["tokens"].cpu().numpy())
    np.testing.assert_array_equal(x[n:], parts[1]["features"].cpu().numpy())
    start = perf_counter()
    choices, unique = selector(net, tok, view, n, device)
    selector_time = perf_counter() - start
    diff = np.abs(before - general(net, tok, view["general"], device)).max(-1)
    return dict(
        **out,
        amountLogits=logits,
        choices=choices,
        choiceRows=unique,
        sim=sim,
        scale=scale,
        keys=view["keys"],
        features=x,
        initial=np.stack(hashes),
        loss=np.stack(traces)[..., 0],
        grad=np.stack(traces)[..., 1],
        trainSeconds=np.array(times),
        testSeconds=seconds,
        prepSeconds=np.array(prep),
        choiceSeconds=np.array(selector_time),
        generalMax=diff,
        generalError=np.array(diff.max()),
        restoreError=np.array(np.abs(logits[:, 0] - logits[:, -1]).max()),
        steps=view["steps"],
        layer=np.array(len(layers) // 3),
    )


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        source=p,
        base=8122,
        memory_type=Memory,
        collect=collect,
    )
