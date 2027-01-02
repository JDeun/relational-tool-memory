"""R6068/69. Frozen forecasts after a shared history of lost predictability."""

import sys
from pathlib import Path

import numpy as np
import rtm_trace_suspend_run as run
import torch

SOURCE = "db4030235f8645eea4e00adad93161167378b17f246454f8ba6e3d5b4c45be8d"
REG = "839aa117d6e8da75d0663380ae6930b34a98e6fb"
ARMS = ("joint", "uniformWake", "off", "outside", "previous", "formula", "trained")


@torch.no_grad()
def execute(
    name,
    model,
    path,
    out,
    *,
    first=6068,
    label="return",
    source=SOURCE,
    registration=REG,
):
    torch.set_num_threads(4)
    n = {"qwen": first, "gemma": first + 1}[name]
    dest = out / f"rtm-autoresearch-{n}-prefix-{label}-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    raw = run.io.load(path, source)
    net, tok, rev, _ = run.base.capture.read.reader(name, model, out)
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Expected frozen")
    meta, values = run.base.capture.capture(
        net, tok, {"prompts": raw["prompts"], "records": np.array(["Transfer:"])}, name
    )
    fields = {k: values[k][None] for k in run.FIELDS}
    reader = run.adapter.TwoWrites(net, name, fields, meta)
    joint = run.memory.Learner(run.base.Writer(52, reader))
    prior = run.base.Writer(72, reader)
    units = len(raw[name + "_outside_readout.0.bias"])
    nn = torch.nn
    outside = run.memory.Learner(
        nn.Sequential(nn.Linear(52, units), nn.Tanh(), nn.Linear(units, 1))
    )
    direct = run.memory.Learner()
    for key, policy in (
        ("joint", joint),
        ("prior", prior),
        ("outside", outside),
        ("direct", direct),
    ):
        policy.load_state_dict(
            {
                k: torch.from_numpy(raw[name + "_" + key + "_" + k])
                for k in policy.state_dict()
            }
        )
        policy.eval()
    rows = []
    for block in torch.from_numpy(raw["query"]).float().split(256):
        value, d, _ = joint.memory(block)
        wake = joint.memory(block, forget=True, hide=False)[0]
        off = run.adapter.balance(reader.raw).reshape(-1).expand(len(block))
        rows.append(
            torch.stack(
                [
                    joint.readout(value),
                    joint.readout(wake),
                    off,
                    outside(block),
                    prior(block[:, :72]),
                    d,
                    direct.memory(block)[1],
                ]
            ).double()
        )
    q = torch.cat(rows, dim=1).numpy()
    if not np.isfinite(q).all():
        raise ValueError("Nonfinite")
    run.io.save(
        dest,
        {
            "run": n,
            "name": name,
            "revision": rev,
            "registration": registration,
            "source": source,
            "arms": ARMS,
            "layout": "Frozen final MLP margins and two direct probabilities, shuffled.",
        },
        {**fields, "query": q},
    )


if __name__ == "__main__":
    execute(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
