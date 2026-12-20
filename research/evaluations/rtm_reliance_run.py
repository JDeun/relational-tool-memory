"""R5944-45. Last-block transfer of the observed episode with paired external controls."""

import json
import sys
from pathlib import Path

import rtm_exemplar_seal as seal
import rtm_failure_log_read as read
import rtm_reliance_tail as tail
import torch

io = read.io
REG = "da0d470a8e90d6a481fc38d9a428f3b6548bf0ba"


def run(name, model, feed, out):
    n = {"qwen": 5944, "gemma": 5945}[name]
    m = json.loads(feed.read_text())
    x = io.load(feed, io.sha(feed))
    related = x.pop("related")
    if (
        m["registration"] != REG
        or m["name"] != name
        or m["run"] != n
        or m["seal"] != seal.digest(x)
    ):
        raise ValueError("Missing sealed input")
    torch.set_num_threads(4)
    out.mkdir(exist_ok=True, parents=True)
    dest = out / f"rtm-autoresearch-{n}-prefix-transfer-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    net, tok, revision, mapped = read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or revision != m["revision"]
        or read.alternatives(tok)[0] != m["question"]["tokenIds"]
    ):
        raise ValueError("Wrong checkpoint or output")
    versions = [p._version for p in net.parameters()]
    before = read.ordinary(net, tok)
    status, v = tail.evaluate(net, name, x, m, related)
    after = read.ordinary(net, tok)
    if (
        not torch.equal(before, after)
        or len(before) != 6
        or not torch.isfinite(after).all()
        or versions != [p._version for p in net.parameters()]
        or any(p.grad is not None for p in net.parameters())
    ):
        raise ValueError("Changed model")
    io.save(
        dest,
        dict(
            status,
            run=n,
            registration=REG,
            source=m["source"],
            seal=m["seal"],
            revision=revision,
            name=name,
            mapped=mapped,
            ordinary=[6, 0],
            arms=tail.ARMS,
            axes="logits=tool,inspection,reported error index,remaining item,display,arm,choice. Gradients at no write. 16 training then 24 calibration then 24 new.",
        ),
        {**v, "related": related},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:]))
