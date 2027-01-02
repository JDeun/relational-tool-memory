"""R5792. Paired evaluation after both conditional decision archives were locked."""

import numpy as np
import rtm_regex_backbone as run
import rtm_regex_backbone_inputs as pack
import rtm_regex_backbone_replay as replay
from rtm_carry_online_budget_confirmation_source_frontier import store_results

REG = "eea1e622f4a677401b59cba4b9fd04dfbe535e23"
HASHES = (
    "6b55c81c38c82b6e20db9532e6a467807a5935da79d00f4f19ae75003a116fa9",
    "772f97891e0a0a62a184d71d891a922b959795756847643caa42852b4b5ef5e3",
)
PACK = "db5244e9cf4e9e6bb615f7be68fdc7122d021207e926d9e6d151bc4b651c3ad7"
DEST = pack.DEST.with_name("rtm-autoresearch-5792-regex-backbone-score.json")
NAMES = ("qwen", "gemma")
KEYS = (
    "run",
    "registration",
    "lock",
    "inputs",
    "sources",
    "names",
    "seeds",
    "arms",
    "weights",
    "rules",
    "horizon",
    "families",
)
MAIN = (0, 0, 2)
N = run.net.NTEST


def load_results():
    rows = []
    for name, sha in zip(NAMES, HASHES, strict=True):
        path = DEST.with_name(f"rtm-autoresearch-{run.RUN[name]}-regex-{name}.json")
        out, audit = replay.load(path, sha)
        assert audit["name"] == name and audit["restored"] <= 1e-8
        assert min(audit["changed"]) > 0
        rows.append((out["decisions"], out["probabilities"]))
    actions, prob = map(np.stack, zip(*rows, strict=True))
    # Shared direct predictions must be independent of the attached backbone.
    for i in (3, 4, 5, 7, 8, 9, 10):
        if i < 7:
            np.testing.assert_allclose(
                prob[0, :, :, i], prob[1, :, :, i], rtol=0, atol=1e-8
            )
        np.testing.assert_array_equal(actions[0, :, i], actions[1, :, i])
    return actions, prob


def open_path(v, dev):
    rng = np.random.default_rng(578902)
    path = pack.plan.m.new_schedule(rng, pack.plan.m.N)
    x = pack.data.observe(rng, path[:, :31], dev["old"])
    past = rng.integers(8, size=len(x))
    other = (past + rng.integers(1, 8, size=len(x))) % 8
    order = rng.permutation(len(x))
    np.testing.assert_array_equal(x[order], v["x"][8192:10240])
    np.testing.assert_array_equal(np.column_stack([other, past])[order], v["reports"])
    return path, order


def unseen_bits(v):
    old = pack.data.base.pred.locked(pack.plan.m.DEST, pack.plan.pred.source.HASH)

    def encode(a):
        return list(map(bytes, np.packbits(a[:, :31, 8], axis=1)))

    fitted = set(encode(old["train"])) | set(encode(v["x"][:8192]))
    return np.array([row not in fitted for row in encode(v["x"][8192:10240])])


def charge(actions, reply, p, q, c2, c3):
    use = actions[..., 0].astype(bool)
    v = {
        "first": actions[..., 1:3][..., None, :, :, :],
        "later": actions[..., 3:][..., None, :, :, :],
        "verify": use[..., None, :, :],
        "horizons": np.array([run.HORIZON]),
        "fee": run.FEE,
    }
    return pack.previous.charge(v, reply, p, q, c2, c3).squeeze(-3)


def stats(loss):
    main = loss[:, :, MAIN[0], MAIN[1], MAIN[2]]
    paired = loss - main[:, :, None, None, None]
    blocks = paired.reshape(*paired.shape[:-1], 4, N // 4)
    se = np.sqrt(blocks.var(axis=-1, ddof=1).sum(-1) / (N // 4)) / 4
    return paired.mean(-1), se


def gate(gain):
    alternatives = gain.copy()
    alternatives[:, :, MAIN[0], MAIN[1], MAIN[2]] = np.inf
    return (alternatives >= 0.001).all(axis=(2, 3, 4))


def report():
    v = pack.data.base.pred.locked(pack.DEST, PACK)
    a, prob = load_results()
    held = unseen_bits(v)
    assert held.sum() == 1706
    dev = pack.data.base.pred.locked(pack.plan.pred.regex.DEST, pack.plan.pred.TOOL)
    old = pack.data.base.pred.locked(pack.previous.shared.DEST, pack.previous.SHA)
    native = pack.data.base.pred.locked(
        pack.plan.conflict.score.DEST, pack.plan.conflict.SHA
    )
    c2, raw = pack.plan.conflict.score.group_costs(old, native["truth"])
    c2 = c2[..., 0]
    c3 = native["costs"][..., 0]
    np.testing.assert_allclose(c2, v["c2"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(c3, v["c3"], atol=1e-12, rtol=0)
    assert raw[..., 1].max() <= 2 and native["perPair"][..., 1].max() <= 3
    path, order = open_path(v, dev)
    output, reply = pack.previous.previous.intervene(v, dev)
    errors = int((output != v["expected"]).sum())
    p, q = path[order, 31], path[order, 32]
    inverse = np.argsort(order)
    clean = a[..., 0, :, :]
    loss = charge(clean, reply, p, q, c2, c3)[..., inverse]
    damaged = charge(a[..., 1, :, :], reply, p, q, c2, c3)[..., inverse]
    recovered = charge(a[..., 2, :, :], reply, p, q, c2, c3)[..., inverse]
    np.testing.assert_array_equal(loss, recovered)
    mask = held[inverse]
    rates = clean[..., 0].mean(-1)
    means = loss.mean(-1)
    family = loss.reshape(*loss.shape[:-1], 4, N // 4).mean(-1)
    novel = loss[..., mask].mean(-1)
    gain, se = stats(loss)
    scores = prob[:, :, 8192:10240]
    errors32 = ((scores[..., 0] - p[:, None]) ** 2).mean(2)
    errors33 = (
        ((scores[..., 1] - q[:, None]) ** 2) * (1 - p[:, None])
        + ((scores[..., 2] - q[:, None]) ** 2) * p[:, None]
    ).mean(2)
    passed = gate(gain) & (errors == 0)
    return (
        {
            "run": 5792,
            "registration": pack.REG,
            "lock": REG,
            "inputs": PACK,
            "sources": HASHES,
            "names": NAMES,
            "seeds": pack.plan.m.SEEDS,
            "arms": run.ARMS,
            "weights": run.WEIGHTS,
            "rules": run.RULES,
            "horizon": run.HORIZON,
            "families": pack.data.FAMILIES,
            "nativeCalls": int(output.size),
            "mismatch": errors,
            "novel": int(mask.sum()),
            "means": means.tolist(),
            "novelMeans": novel.tolist(),
            "passed": passed.tolist(),
            "axes": "means=backbone,seed,arm,report weight,verification rule; loss adds unshuffled history; gain=control minus hidden/estimated/selective; output=shuffled history,report; mse32 and mse33=backbone,seed,first seven arms",
        },
        {
            "loss": loss,
            "means": means,
            "novel": novel,
            "novelMask": mask,
            "byFamily": family,
            "gain": gain,
            "pairedSE": se,
            "checkRate": rates,
            "passed": passed,
            "path": path,
            "order": order,
            "decoded": reply,
            "output": output,
            "mse32": errors32,
            "mse33": errors33,
            "damaged": damaged.mean(-1),
            "c2": c2,
            "c3": c3,
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
