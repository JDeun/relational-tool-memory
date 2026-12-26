"""R6060/61. Learn a hypothesis filter and an in-model readout together."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_clause_adapter as adapter
import rtm_trace_run as base
import rtm_trace_suspend_memory as memory
import rtm_trace_suspend_ordinary as ordinary
import torch
from torch import nn

io = base.io
REG = "afd3f8cf50f92c42b4428ba10fcd69dfa2e49378"
SOURCE = "98e013da540c5fe976ca04993d89e39cc2b3049e3676b141d521312007504d64"
ARMS = (
    "joint",
    "episode",
    "relation",
    "off",
    "outside",
    "forget",
    "previous",
    "formula",
    "trained",
)
FIELDS = ("mlpInput", "residual", "gate", "logits")


@torch.no_grad()
def general(net, tok, name, learner, records):
    # Each unrelated question is paired with a distinct prior history. Force
    # that history into both answer orders, using the same writer and sign.
    meta, rows = base.capture.capture(
        net,
        tok,
        {"prompts": ordinary.prompts().reshape(-1), "records": np.array(["General:"])},
        name,
    )
    fields = {k: rows[k].reshape(24, 2, -1) for k in FIELDS}
    w = adapter.TwoWrites(net, name, fields, meta)
    forced = base.Writer(52, w)
    forced.load_state_dict(learner.readout.state_dict())
    data = learner.memory(records[:24])[0]
    raw = w.raw.numpy()
    off = w.read(w.x)[1].numpy()
    values = forced.inputs(data)
    active = w.read(values)[1].numpy()
    metrics = ordinary.measure(raw, off, active)
    if metrics["maxLogit"][1] > 1e-3:
        raise ValueError("Unrelated prompt replay mismatch")
    # Confirm the replay against actual end-to-end interventions.
    inp = torch.stack([w.x, values]).flatten(1, 2).numpy()
    expected = np.stack([off, active]).reshape(2, 48, 2)
    ids, errs = adapter.tail.live(
        net, tok, ordinary.prompts().ravel(), inp, expected, w.ids
    )
    return [len(set(ids)), max(errs)], {"general_" + k: a for k, a in metrics.items()}


@torch.no_grad()
def infer(joint, outside, direct, prior, x):
    readings = []
    for block in x.split(256):
        value, d, p = joint.memory(block)
        masked = joint.memory(block, forget=True)[0]
        episode = value.clone()
        episode[:, 36:] = 0
        relation = value.clone()
        relation[:, :36] = 0
        reader = joint.readout
        off = adapter.balance(reader.reader.raw).reshape(-1).expand(len(block))
        scores = torch.stack(
            [
                reader(value),
                reader(episode),
                reader(relation),
                off,
                outside(block),
                reader(masked),
                prior(block[:, :72]),
                d,
                direct.memory(block)[1],
            ]
        )
        readings.append((scores.double(), p))
    values = torch.cat([a for a, _ in readings], dim=1).numpy()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite frozen readouts")
    return values, torch.cat([p for _, p in readings]).numpy()


def run(name, model, path, out):
    torch.set_num_threads(4)
    n = {"qwen": 6060, "gemma": 6061}[name]
    out.mkdir(exist_ok=True, parents=True)
    dest = out / f"rtm-autoresearch-{n}-prefix-suspend-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    arrays = io.load(path, SOURCE)
    m = json.loads(path.read_text())
    net, tok, rev, mapped = base.capture.read.reader(name, model, out)
    if (
        m["registration"] != REG
        or rev != m["revisions"][n - 6060]
        or net.training
        or any(p.requires_grad for p in net.parameters())
    ):
        raise ValueError("Invalid model")
    versions = [p._version for p in net.parameters()]
    before = base.capture.read.ordinary(net, tok)
    meta, values = base.capture.capture(
        net,
        tok,
        {"prompts": arrays["prompts"], "records": np.array(["Transfer:"])},
        name,
    )
    fields = {k: values[k][None] for k in FIELDS}
    reader = adapter.TwoWrites(net, name, fields, meta)
    x = {k: torch.from_numpy(v).float() for k, v in arrays.items() if k != "prompts"}
    torch.manual_seed(base.SEED)
    joint = memory.Learner(base.Writer(52, reader))
    size = sum(p.numel() for p in joint.readout.parameters())
    units = (size - 1) // 54
    outside = memory.Learner(
        nn.Sequential(nn.Linear(52, units), nn.Tanh(), nn.Linear(units, 1))
    )
    direct = memory.Learner()
    prior = base.Writer(72, reader)
    prior.load_state_dict({k: x[name + "_" + k] for k in prior.state_dict()})
    draw = torch.from_numpy(
        np.random.default_rng(base.SEED).integers(
            len(x["trainY"]), size=(base.STEPS, base.BATCH)
        )
    )
    v = {"draw": draw.numpy()}
    times = {}
    sizes = {}
    for key, policy in (("joint", joint), ("outside", outside), ("direct", direct)):
        sizes[key] = sum(p.numel() for p in policy.parameters())
        times[key], v[key + "Loss"] = base.fit(policy, x["trainX"], x["trainY"], draw)
        v[key + "Dynamics"] = policy.memory.dynamics().detach().numpy()
        v.update(
            {key + "_" + k: t.detach().numpy() for k, t in policy.state_dict().items()}
        )
    print("finished training", times, flush=True)
    for key in ("devX", "query"):
        start = perf_counter()
        v[key], v[key + "Prior"] = infer(joint, outside, direct, prior, x[key])
        times[key] = perf_counter() - start
    print("finished forecasts", times, flush=True)
    with torch.no_grad():
        revision = torch.stack([joint.memory(part)[0] for part in x["revision"]])
        status, changed = base.correction(
            net, tok, joint.readout, revision, arrays["prompts"]
        )
        general_live, general_data = general(net, tok, name, joint, x["revision"][0])
    if not (
        torch.equal(before, base.capture.read.ordinary(net, tok))
        and len(before) == 6
        and versions == [p._version for p in net.parameters()]
        and not any(p.grad is not None for p in net.parameters())
    ):
        raise ValueError("Backbone changed")
    io.save(
        dest,
        {
            "run": n,
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "source": SOURCE,
            "registration": REG,
            "arms": ARMS,
            "sizes": sizes,
            "times": times,
            "ordinary": [6, 0],
            "generalLive": general_live,
            "tailTrainRows": 2 * draw.numel(),
            "tailScoreRows": 10 * (len(x["query"]) + len(x["devX"])),
            "layout": "Arms x shuffled rows. First seven are raw margins, last two probabilities. Prior is 6 active and 6 suspended beliefs BEFORE the current outcome.",
            **status,
        },
        {**fields, **v, **changed, **general_data},
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(a) for a in sys.argv[2:]))
