"""R6062 supplementary frozen rerun. Cross uniform wake with hidden identity."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_trace_suspend_run as run
import torch


@torch.no_grad()
def execute(name, model, root, out, digest):
    torch.set_num_threads(4)
    n = {"qwen": 6060, "gemma": 6061}[name]
    prefix = "rtm-autoresearch-"
    path = root / f"{prefix}{n}-prefix-suspend-{name}.json"
    dest = out / f"{prefix}6062-prefix-wake-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    raw = run.io.load(path, digest)
    manifest = json.loads(path.read_text())
    inputs = run.io.load(root / f"{prefix}6059-prefix-suspend-feed.json", run.SOURCE)
    net, tok, rev, _ = run.base.capture.read.reader(name, model, out)
    if (
        rev != manifest["revision"]
        or net.training
        or any(p.requires_grad for p in net.parameters())
    ):
        raise ValueError("Expected same frozen model")
    meta, values = run.base.capture.capture(
        net,
        tok,
        {"prompts": inputs["prompts"], "records": np.array(["Transfer:"])},
        name,
    )
    fields = {k: values[k][None] for k in run.FIELDS}
    for key, val in fields.items():
        np.testing.assert_allclose(val, raw[key], rtol=0, atol=1e-5)
    reader = run.adapter.TwoWrites(net, name, fields, meta)
    joint = run.memory.Learner(run.base.Writer(52, reader))
    joint.load_state_dict(
        {k: torch.from_numpy(raw["joint_" + k]) for k in joint.state_dict()}
    )
    collected = []
    for x in torch.from_numpy(inputs["query"]).float().split(256):
        logits = []
        for forget, hide in (
            (False, False),
            (True, True),
            (True, False),
            (False, True),
        ):
            value, _, _ = joint.memory(x, forget=forget, hide=hide)
            logits.append(joint.readout(value))
        collected.append(torch.stack(logits).double())
    a = torch.cat(collected, dim=1).numpy()
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite")
    np.testing.assert_allclose(a[:2], raw["query"][[0, 5]], rtol=0, atol=1e-5)
    run.io.save(
        dest,
        {
            "run": 6062,
            "name": name,
            "revision": rev,
            "source": digest,
            "inputs": run.SOURCE,
            "replayError": float(abs(a[:2] - raw["query"][[0, 5]]).max()),
            "arms": ["joint", "both", "wake", "hide"],
        },
        {"query": a},
    )


if __name__ == "__main__":
    execute(sys.argv[1], *(Path(x) for x in sys.argv[2:5]), sys.argv[5])
