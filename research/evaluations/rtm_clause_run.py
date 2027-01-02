"""R5979/80. Frozen checkpoint with matched inside and outside role adapters."""

import json
import sys
from pathlib import Path

import rtm_clause_adapter as tail
import rtm_failure_log_read as read
import torch

io = read.io
REG = "a2dd8f0b647d2a5a259e57beb8021f323b6f3023"


def run(name, model, feed, out):
    n = {"qwen": 5979, "gemma": 5980}[name]
    m = json.loads(feed.read_text())
    x = io.load(feed, io.sha(feed))
    if (
        m["registration"] != REG
        or m["name"] != name
        or m["run"] != n
        or set(x)
        != {"record", "index", "prompts", "mlpInput", "residual", "gate", "logits"}
        or x["prompts"].shape != (192, 2)
    ):
        raise ValueError("Missing sealed input")
    torch.set_num_threads(4)
    out.mkdir(exist_ok=True, parents=True)
    dest = out / f"rtm-autoresearch-{n}-prefix-binding-{name}.json"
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
    status, v = tail.evaluate(net, tok, name, x, m)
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
            feed=io.sha(feed),
            revision=revision,
            name=name,
            mapped=mapped,
            ordinary=[6, 0],
            axes="logits=orientation positive/negative/restored, arm, notice, order, token. State omits arm, joint only. First 64 training, remainder shuffled. axes=memory selection,notice,role or event.",
        ),
        v,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:]))
