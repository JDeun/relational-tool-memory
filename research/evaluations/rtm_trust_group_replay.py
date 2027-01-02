"""R1455. Frozen R1453 and R1448 weights on R1381 inputs, without target files."""

import argparse
from pathlib import Path
from time import perf_counter

import rtm_trust_group_fit as model
import rtm_trust_unique_trial as trial
import torch

query, fit, b, digest = model.query, model.fit, model.b, model.digest
INPUT = "3f601b8ad5e405128117026194c481a177b3db871fccb686d4b30f1db84afda0"
OLDER = "483b557131cdaf562d243840e1a8b4cb05f394aed8b0eba7fa46e7a05c49312c"
MAIN = "71cf2a311997f5be78bcefb69ee8af71c6d2a4087590d4c4087ed3fa76e7ed01"
PATH = trial.root / "rtm-autoresearch-1455-replay.json.gz"


def inputs():
    raw = b.fresh.read(trial.panel.DIRECT)
    assert digest(raw) == INPUT
    rows = raw["entries"]
    assert len({j for item in rows for j in item["instances"]}) == 512
    assert [item["version"] for item in rows] == list(trial.fresh.VERSIONS)
    x = torch.tensor([item["x"] for item in rows], dtype=torch.float32)
    odds = torch.tensor([item["odds"] for item in rows], dtype=torch.float32)
    assert x.shape == (16, 16, 64, 8) and odds.shape == x.shape[:-1]
    return fit.make({"x": x.reshape(-1, 8).tolist(), "odds": odds.flatten().tolist()})


def weights():
    main, old = (b.fresh.read(p) for p in (model.PATH, query.PATH))
    assert digest(main) == MAIN and digest(old) == OLDER
    assert main["revision"] == old["revision"] == fit.qwen.checkpoint.REVISION
    return main, torch.tensor(old["learned"][query.PRIMARY]["matrix"])


def sites(x):
    return [
        j * 1024 + k
        for j in range(16)
        for k in (0, int(x[j * 1024 : (j + 1) * 1024, 5].argmax()))
    ]


@torch.no_grad()
def forward(net, cache, x, odds, w, p):
    ids = torch.tensor(sites(x))
    q, ref, _, scale = (v[ids] for v in cache[query.PRIMARY])
    mem = query.write.writes(x[ids], w)
    f = net.full(q, mem)
    zero = net.full(q, torch.zeros_like(mem))
    v = fit.predict(x[ids], odds[ids], (f - zero) / scale)
    error = (v - torch.tensor(p, dtype=v.dtype)[ids]).abs().max().item()
    diff = (zero - ref).abs().max().item()
    assert error <= 1e-5 and diff <= 1e-8
    return {"ids": ids.tolist(), "pred": v.tolist(), "error": error, "zero": diff}


def run(path):
    x, odds = inputs()
    main, old = weights()
    net = query.write.Query(path)
    assert digest(net.basis.tolist()) == main["basis"]
    before = net.net.ordinary()
    cache, prep = query.prepare(net, x)
    pred, times, _, checks = model.predict(net, cache, x, odds, main["learned"])
    with torch.no_grad():
        start = perf_counter()
        rows = []
        for ids in torch.arange(len(x)).split(query.BATCH):
            s = query.score(net, cache, x[ids], old, ids, query.PRIMARY)
            rows.append(query.train.adjust(x[ids], s))
        pred[query.PRIMARY] = torch.cat(rows).tolist()
        times[query.PRIMARY] = perf_counter() - start
    hook = forward(
        net,
        cache,
        x,
        odds,
        torch.tensor(main["learned"][model.PRIMARY]["matrix"]),
        pred[model.PRIMARY],
    )
    assert torch.equal(before, net.net.ordinary())
    assert all(
        not p.requires_grad and p.grad is None for p in net.net.model.parameters()
    )
    return {
        "run": 1455,
        "primary": model.PRIMARY,
        "parents": [INPUT, MAIN, OLDER],
        "predictions": pred,
        "times": times,
        "reference": prep,
        "hook": hook,
        "shape": list(before.shape),
        "ordinary": 0,
        "checks": checks,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    result = run(args.checkpoint)
    b.fresh.write(PATH, result)
    assert b.fresh.read(PATH) == result
    print(digest(result), result["checks"], result["hook"]["error"])
