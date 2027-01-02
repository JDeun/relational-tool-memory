"""R1253. Replay an execution check without rewriting any earlier predictions."""

import numpy as np
import rtm_trust_confirm_capture as signed
import torch

choice, plan, b, root, digest = (
    signed.choice,
    signed.plan,
    signed.b,
    signed.root,
    signed.digest,
)
PATH = root / "rtm-autoresearch-1253-windows.json.gz"
LOCK = "7857fcf6fa2ffd2e4d52f3a376fdb05eedba7fb0a54bd45cb4e35a0196d106c0"
MODES = ("persist", "current", "until", "different")


def masks(steps, changed):
    begin = np.array(steps)
    end = np.r_[begin[1:], 64]
    now = np.arange(64)
    persist = now >= begin[:, None]
    return np.stack(
        [
            persist,
            now == begin[:, None],
            persist & (now < end[:, None]),
            persist & np.array(changed)[:, None],
        ]
    )


def forecast(args, h, ref, options, record):
    assert record["steps"] == options["steps"] == ref["steps"]
    assert (
        record["version"] == options["version"] and record["group"] == options["group"]
    )
    steps = ref["steps"]
    original = np.asarray(ref["joint"])
    ledger = dict(zip(steps, ref["replies"], strict=True))
    replayed, _ = choice.prefix(args, h, ledger, 64)
    np.testing.assert_allclose(replayed, original, atol=1e-10, rtol=0)
    kept = []
    for j, (t, bit) in enumerate(zip(steps, record["answers"], strict=True)):
        z, _ = choice.prefix(choice.add(args, t, bit), h, ledger, 64)
        np.testing.assert_array_equal(z[:t], replayed[:t])
        z[:t] = original[:t]
        np.testing.assert_allclose(z[t], options["joint"][j][bit], rtol=0, atol=1e-10)
        unweighted, _ = choice.prefix(choice.add(args, t, bit, 0.5), h, ledger, 64)
        np.testing.assert_array_equal(unweighted, replayed)
        kept.append(z)
    changed = np.asarray(record["answers"]) != options["degraded"]
    return {
        "changed": changed.tolist(),
        "masks": masks(steps, changed).tolist(),
        "post": np.stack(kept).tolist(),
    }


def verify(doc, raw, paths, original):
    for i, t in enumerate(original["firstDifference"]["active"]):
        left = doc["entries"][2 * i]
        right = doc["entries"][2 * i + 1]
        for name in left["pick"]:
            a, c = left["pick"][name], right["pick"][name]
            stop = t
            if left["steps"][a] < t or right["steps"][c] < t:
                assert a == c and left["steps"][a] == right["steps"][c]
                if (
                    raw["entries"][2 * i]["answers"][a]
                    != raw["entries"][2 * i + 1]["answers"][c]
                ):
                    stop = left["steps"][a]

            def block(idx, j, count=stop):
                v = paths[idx]
                z = np.array(original["paths"][idx]["active"]["joint"])[:count]
                mask = np.array(v["masks"])[:, j, :count]
                return np.where(
                    mask[:, :, None, None], np.array(v["post"][j])[:count], z
                )

            np.testing.assert_allclose(
                block(2 * i, a), block(2 * i + 1, c), atol=1e-10, rtol=0
            )


def prepare():
    doc = b.fresh.read(choice.PATH)
    raw = b.fresh.read(signed.PATH)
    original = b.fresh.read(plan.PATH)
    assert digest(doc) == signed.LOCK == raw["choices"] and digest(raw) == LOCK
    assert digest(original) == choice.old.LOCK == doc["source"]
    paths = [None] * 128
    for idx, _, _, _, _, args, h, ref in choice.paths(original):
        paths[idx] = forecast(args, h, ref, doc["entries"][idx], raw["entries"][idx])
    verify(doc, raw, paths, original)
    return {"run": 1253, "observations": LOCK, "choices": signed.LOCK, "entries": paths}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
