"""R5932/33. Replay each possible report before any answer is requested."""

import json
import sys
from pathlib import Path

import rtm_exemplar_seal as seal
import rtm_exemplar_tail as tail
import rtm_failure_log_read as read
import torch

io = read.io
SOURCE = "f1a9e7fe1b88a562c568becedc4ee5eee1a767e3132e66cb76d40e30f500a6d8"
SEALS = {
    "qwen": "7cdcbdd76ae168690709c372d403fb13be09f08435d926bad9cd6f59784aa5de",
    "gemma": "b967d29a84e54afd2b16b6065bce744ce51c9ec81564749f6f3496098814140e",
}


def run(name, model, data, out):
    n = {"qwen": 5932, "gemma": 5933}[name]
    meta = json.loads(data.read_text())
    x = io.load(data, io.sha(data))
    if (
        meta["registration"] != seal.REG
        or meta["name"] != name
        or meta["seal"] != SEALS[name]
        or seal.digest(x) != SEALS[name]
    ):
        raise ValueError("Invalid feed")
    torch.set_num_threads(4)
    out.mkdir(exist_ok=True, parents=True)
    path = out / f"rtm-autoresearch-{n}-prefix-exemplar-{name}.json"
    if path.exists() or path.with_suffix(".npz").exists():
        raise FileExistsError(path)
    net, tok, revision, mapped = read.reader(name, model, out)
    if (
        revision != meta["revision"]
        or net.training
        or any(p.requires_grad for p in net.parameters())
        or read.alternatives(tok)[0] != meta["question"]["tokenIds"]
    ):
        raise ValueError("Changed checkpoint")
    versions = [p._version for p in net.parameters()]
    before = read.ordinary(net, tok)
    checks, v = tail.evaluate(net, name, x, meta)
    after = read.ordinary(net, tok)
    if not torch.equal(before, after) or versions != [
        p._version for p in net.parameters()
    ]:
        raise ValueError("Changed baseline")
    io.save(
        path,
        {
            "run": n,
            "name": name,
            "registration": seal.REG,
            "source": SOURCE,
            "revision": revision,
            "mapped": mapped,
            "seal": SEALS[name],
            "ordinary": [len(before), 0],
            "arms": tail.ARMS,
            "axes": "tool,inspected item,report (message index),other item,display,arm,choice",
            **checks,
        },
        v,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:]))
