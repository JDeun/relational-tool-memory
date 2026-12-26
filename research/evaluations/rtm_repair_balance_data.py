"""R6156. A new cohort with paired opposite labels at the same update budget."""

import numpy as np
import rtm_repair_balance_tools as held
import rtm_repair_bridge_data as old

N = old.N
io = old.io
PINS = old.PINS
REG = "237397b8ac490aa6f225ab9b4a7637a6afa8f49b"
file = old.file
DEST = file(6156, "balance-data")


def held_cases():
    rng = np.random.default_rng(615601)
    visible = np.array(list(old.product(range(3), (-1, 1), *([(-1, 1)] * 6))))
    rng.shuffle(visible)
    k, raw, sign = visible[:, 0], visible[:, 1], visible[:, 2:]
    source, context, query, order = old.addresses(rng, sign)
    wrong = rng.choice([False, True], sign.shape)
    receipt = np.array(
        [
            [held.run(int(j), bool(v), True)[1] for v in row]
            for j, row in zip(k, wrong, strict=True)
        ]
    )
    np.testing.assert_array_equal(receipt == "", wrong)
    report = np.where(wrong, 1, -1) * np.take_along_axis(sign, order, axis=1)
    return {
        "source": source + 100000,
        "context": context + 100000,
        "query": query + 100000,
        "order": order,
        "raw": raw,
        "pair": k + 3,
        "receipt": receipt,
        "report": report,
    }


def paired(a):
    b = {}
    for key, x in a.items():
        if key == "prompts":
            b[key] = x
            continue
        y = x.copy()
        sel = np.arange(N).reshape(-1, 32)
        src = sel[:, :16].ravel()
        dst = sel[:, 16:].ravel()
        y[dst] = x[src]
        if key in ("report", "train"):
            y[dst] *= -1
        b[key] = y
    return b


def report():
    a = io.load(old.DEST, PINS[6148])
    for k, x in held_cases().items():
        a[k] = np.concatenate([a[k][:N], x])
    prompts = []
    for j, names in enumerate(held.NAMES):
        msg = held.run(j, False, None)[1]
        if not msg or msg != held.run(j, True, None)[1]:
            raise ValueError("Visible side")
        prompts.append(old.old.base.question(msg, names.split(" / ")))
    a["prompts"] = np.vstack((a["prompts"][:3], prompts))
    b = paired(a)
    for j, y in zip(b["pair"][:N], b["train"], strict=True):
        if (old.call(j, y == 1, True) == "") != (y == 1):
            raise ValueError("Counterfactual label mismatch")
    return {
        "run": 6156,
        "registration": REG,
        "source": PINS[6148],
        "seed": 615601,
        "layout": "R6148 original development and new held operations. Keys with paired_ prefix replace the second half of each training minibatch with the opposite verified target and all historical reports reversed.",
    }, {**a, **{"paired_" + k: v for k, v in b.items() if k != "prompts"}}


if __name__ == "__main__":
    io.save(DEST, *report())
