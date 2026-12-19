"""R1827. Freeze scores for every single-fault query and its seven possible checks."""

import sys
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_analog_residual as prior
import torch

exp, mem, net = prior.exp, prior.mem, prior.train.net
LOCK = "7c5f87ce410bca222c9a0425d0dd21b72a61a09d30ae7137a9fe5024b2b450e9"
PATH = mem.data.root / "rtm-autoresearch-1827-verify.npz"
TIMES = mem.data.root / "rtm-autoresearch-1827-times.json"
ARMS = (*exp.KINDS, "same_mixed")
MASKS = np.array(
    [[i in s for i in range(7)] for n in range(3) for s in combinations(range(7), n)],
    bool,
)
# After toggling slot j in single-fault state i, use the corresponding cached state.
NEXT = np.empty((7, 7), int)
for i in range(7):
    for j in range(7):
        state = MASKS[i + 1] ^ MASKS[j + 1]
        (NEXT[i, j],) = np.flatnonzero((MASKS == state).all(1))


def combine(clean, alt, mask):
    assert clean.shape == alt.shape and clean.shape[1] == 72
    columns = np.repeat(mask, 8)
    x = clean.clone()
    x[:, :56][:, columns] = alt[:, :56][:, columns]
    return x


def make(pair, bank, idx, dist):
    clean = prior.assemble(pair, bank, idx, dist, "internal")
    alt = prior.assemble(pair, (bank[1], bank[0], bank[2]), idx, dist, "internal")
    assert torch.equal(clean[:, 56:], alt[:, 56:])
    assert torch.equal(
        combine(clean, alt, MASKS[1]), prior.assemble(pair, bank, idx, dist, "damaged")
    )
    assert torch.equal(combine(alt, clean, np.ones(7, bool)), clean)
    return clean, alt


@torch.no_grad()
def evaluate(model, features, w, k):
    def score(x):
        return torch.cat([exp.score(model, b, w, k) for b in x.split(128)])

    start = perf_counter()
    scores = torch.stack([score(combine(*features, mask)) for mask in MASKS])
    elapsed = perf_counter() - start
    assert scores.isfinite().all()
    return scores.numpy(), elapsed


@torch.no_grad()
def check(model, features, w):
    # Validate both the original and alternative states in full Qwen.
    selected = np.array([0, 1, 2, 7, 8, 13, 21, 28])
    x = torch.cat(
        [
            combine(*(v[i : i + 1] for v in features), MASKS[j])
            for i, j in enumerate(selected)
        ]
    )
    z = net.corners(exp.writes(x, w, "internal"))
    raw = model.full(z)
    delta = exp.contrast(net.net.joint(raw)) / model.scale[False]
    errors = [
        (raw - model.logits(z)).abs().max().item(),
        (delta - exp.score(model, x, w, "internal")).abs().max().item(),
    ]
    assert max(errors) < 1e-8
    return np.array(errors)


def prepare(path):
    assert (
        mem.data.seal.sha(prior.PATH) == LOCK
        and mem.data.seal.sha(mem.PATH) == exp.LOCK
    )
    rows, y = mem.inputs()
    bank = exp.episodes(rows["train"], y)
    start = perf_counter()
    model = net.Reader(path)
    times = {"model": perf_counter() - start, "read": {}}
    before = model.base.net.ordinary()
    doc = {
        "names": np.array(ARMS),
        "masks": MASKS,
        "next": NEXT,
        "source": np.array(LOCK),
    }
    with (
        np.load(prior.PATH, allow_pickle=False) as old,
        np.load(mem.PATH, allow_pickle=False) as f,
    ):
        for key in mem.study.KEYS:
            pair = rows[key]
            features = make(pair, bank, f[key + "Index"], f[key + "Distance"])
            scores = []
            for k in ARMS:
                w = torch.from_numpy(
                    old[("internal" if k == "same_mixed" else k) + "W"]
                )
                s, elapsed = evaluate(model, features, w, k)
                times["read"][k] = times["read"].get(k, 0.0) + elapsed
                scores.append(s)
                np.testing.assert_array_equal(
                    s[0], old[key + "Score"][exp.NAMES.index(k)]
                )
                if k == "internal":
                    np.testing.assert_array_equal(
                        s[1], old[key + "Score"][exp.NAMES.index("damaged")]
                    )
                    doc[key + "Checks"] = check(model, features, w)
                print(key, k, elapsed, flush=True)
            doc[key] = np.stack(scores)
            assert doc[key].shape == (6, 29, 1792)
    assert before.shape == (6, 248320) and torch.equal(
        before, model.base.net.ordinary()
    )
    doc["ordinary"] = np.array([6, 248320, 0])
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    mem.head.io.save(doc, times, PATH, TIMES, 1827)
