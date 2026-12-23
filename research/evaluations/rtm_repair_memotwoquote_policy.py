"""R8419. Learn the outer instruction and the need for history separately."""

import numpy as np
import rtm_repair_memotwoacct_data as old
import rtm_repair_memotwoacct_policy as route
import rtm_repair_memotwoquote_data as data

ARMS = (
    "split",
    "full",
    "product",
    "outsideOnly",
    "insideOnly",
    "charSplit",
    "charFull",
)


def readout(gram, indices, quoted, kind):
    n = len(kind)
    full, outer, inner = (gram[i[:, None], i[None, :]] for i in indices.T)
    positive = np.isin(kind, [0, 5])

    def fit(kernel, mask):
        ix = np.flatnonzero(mask)
        y = 2.0 * positive[ix] - 1
        coef = np.linalg.solve(kernel[np.ix_(ix, ix)] + 0.1 * np.eye(len(ix)), y)
        return kernel[n:, ix] @ coef

    all_rows = np.ones(n, bool)
    # The first four training labels vary the outer instruction around
    # identical requests. The last two are the unique standalone contents.
    wrapper = fit(outer, kind < 4)
    wrapper[~quoted[n:]] = 1.0
    content = fit(inner, kind >= 5)
    return np.column_stack(
        [
            np.minimum(wrapper, content),
            fit(full, all_rows),
            fit(outer * inner, all_rows),
            wrapper,
            content,
        ]
    )


def role(raw, old_raw, sign, parts):
    events = np.concatenate([old_raw["means"][:768, :3], raw["event"]])
    original = route.bind(events, sign[:, 0])
    flip = parts["mirror"]
    score = 0.5 * (original - original[flip])
    named, first = route.address(parts["events"])
    if not named.all():
        raise ValueError("Missing account")
    return np.where(score >= 0, first, 1 - first), score, original


def report():
    public = data.read(8416)
    sign = old.read(8398)["sign"].astype(float)
    index, quoted, kind = (public[k] for k in ("index", "quoted", "trainKind"))
    kernel, ix = route.gram(public["bank"])
    char = readout(kernel, ix[index], quoted, kind)
    accounts, bindings, scores, unmirrored = [], [], [], []
    for j in range(2):
        raw = data.read(8417 + j)
        account, bind, orig = role(raw, old.read(8399 + j), sign, public)
        x = route.unit(raw["mean"])
        z = route.unit(raw["last"])
        neural = readout(0.5 * (x @ x.T + z @ z.T), index, quoted, kind)
        scores.append(np.column_stack([neural, char[:, :2]]))
        accounts.append(account)
        bindings.append(bind)
        unmirrored.append(orig)
    score = np.stack(scores)
    if not np.isfinite(score).all():
        raise ValueError("Non-finite predictions")
    return {
        "run": 8419,
        "registration": data.REG,
        "sources": [data.PINS[i] for i in (8398, 8399, 8400, 8416, 8417, 8418)],
        "arms": ARMS,
        "models": data.MODELS,
        "layout": "Request scores by model, test action and arm. Account selection from each event prefix is shared by all action readers. A positive score permits lookup.",
    }, {
        "account": np.stack(accounts),
        "binding": np.stack(bindings),
        "unmirrored": np.stack(unmirrored),
        "score": score,
        "permit": score > 0,
    }


if __name__ == "__main__":
    data.io.save(data.file(8419, "policy"), *report())
