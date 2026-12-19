"""R1306. Reserve the last recheck budget for a single execution-path check."""

import numpy as np
import rtm_trust_windows as win
import torch

b, choice, plan, digest = win.b, win.choice, win.plan, win.digest
PATH = win.root / "rtm-autoresearch-1306-reserve.json.gz"


def decision(entry):
    # Only the first seven ordinary rechecks are observed.
    def until(x):
        return next((i for i, v in enumerate(x[:7]) if v), 7)

    return {
        "conflict": until(entry["conflict"]),
        "value": until(np.asarray(entry["value"][:7]) >= 0.0005),
        **{
            f"risk_{n}": until(np.asarray(entry["risk"][:7]) >= n / 100)
            for n in (10, 25, 50)
        },
        **{f"fixed_{i + 1}": i for i in range(8)},
    }


def schedule(args, h, prices, ledger, dummy):
    seen = []

    def get(t):
        seen.append(t)
        if len(seen) == 8:
            return dummy
        return ledger[t]

    used, _, _ = plan.policy.trace(*args, h, set(), get, "active", prices, verify=False)
    assert list(used) == seen and list(used)[:-1] == list(ledger)
    return seen


def forecast(args, h, prices, ref, entry, raw):
    steps = ref["steps"]
    assert entry["steps"] == raw["steps"] == steps and len(set(steps)) == 8
    ledger = dict(zip(steps[:7], ref["replies"][:7], strict=True))
    assert (
        schedule(args, h, prices, ledger, 0)
        == schedule(args, h, prices, ledger, 1)
        == steps
    )
    pick = decision(entry)
    assert pick == entry["pick"]
    prior = choice.prefix(args, h, ledger, 64)[0]
    last = steps[-1]
    np.testing.assert_allclose(prior[:last], ref["joint"][:last], rtol=0, atol=1e-10)
    branches = []
    different = []
    for j, t in enumerate(steps):
        bit = raw["answers"][j]
        different.append(bool(bit != args[2][t][3]))
        alt = choice.add(args, t, bit)
        post = choice.prefix(alt, h, ledger, 64)[0]
        np.testing.assert_array_equal(prior[:t], post[:t])
        if j < 7:
            np.testing.assert_allclose(
                post[t], entry["joint"][j][bit], rtol=0, atol=1e-10
            )
        branches.append(post)
    # No later recheck follows the seventh one.
    masks = win.masks(steps, different)
    masks[2, 6] = masks[0, 6]
    return {
        "pick": pick,
        "steps": steps,
        "replies": list(ledger.values()),
        "answers": raw["answers"],
        "prior": prior.tolist(),
        "post": np.stack(branches).tolist(),
        "masks": masks.tolist(),
    }


def verify(left, right):
    for pick in left["pick"]:

        def events(v, name=pick):
            j = v["pick"][name]
            return sorted(
                [(s, 0, r) for s, r in zip(v["steps"][:7], v["replies"], strict=True)]
                + [(v["steps"][j], 1, v["answers"][j])]
            )

        stop = 64
        for (s, i, r), (t, j, u) in zip(events(left), events(right), strict=True):
            assert (s, i) == (t, j)
            if r != u:
                stop = s
                break

        def prefixes(row, name=pick, n=stop):
            k = row["pick"][name]
            masks = np.asarray(row["masks"])[:, k, :n, None, None]
            return np.where(
                masks, np.asarray(row["post"][k])[:n], np.asarray(row["prior"])[:n]
            )

        np.testing.assert_allclose(prefixes(left), prefixes(right), rtol=0, atol=1e-10)


def prepare():
    original = b.fresh.read(plan.PATH)
    doc = b.fresh.read(choice.PATH)
    raw = b.fresh.read(win.signed.PATH)
    data = b.fresh.read(plan.price.PATH)
    assert digest(original) == doc["source"] == choice.old.LOCK
    assert digest(doc) == raw["choices"] == win.signed.LOCK and digest(raw) == win.LOCK
    assert digest(data) == plan.PRICES
    prices = {k: np.asarray(v) for k, v in data["prices"].items()}
    rows = [None] * 128
    for i, _, v, _, g, args, h, ref in choice.paths(original):
        entry = doc["entries"][i]
        saved = raw["entries"][i]
        assert (
            entry["group"] == g == saved["group"]
            and entry["version"] == v == saved["version"]
        )
        rows[i] = forecast(args, h, prices, ref, entry, saved)
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        verify(left, right)
    return {
        "run": 1306,
        "observations": win.LOCK,
        "source": choice.old.LOCK,
        "entries": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(digest(doc))
