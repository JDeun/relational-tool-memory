"""R8296. Audit the live role gate and lock its one-vector controls."""

import numpy as np
import rtm_repair_memobindroles_data as p
from rtm_repair_memobindroles_replay import replay

io, PINS = p.io, p.PINS
DEST = p.file(8296, "policy")
NAMES = ("role", "suffix", "instructionEnd", "always", "never")


def load(j):
    name = p.MODELS[j]
    return io.load(p.file(8294 + j, name), PINS[8294 + j]), io.load(
        p.p.file(8273 + j, name), PINS[8273 + j]
    )


def features(x, part):
    return {k: x[part + k] for k in ("Mean", "End", "Query")}


def stack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def single(train, test, y):
    def unit(x):
        x = x.astype(float)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    a, b = unit(train), unit(test)
    center = a.mean(0)
    a -= center
    return (b - center) @ (a.T @ np.linalg.solve(a @ a.T + 0.01 * np.eye(len(a)), y))


def predict(x, old, v):
    eq = np.testing.assert_array_equal
    train, test = features(x, "train"), features(x, "test")
    y = v["labels"]
    ref = replay(train, y, test, old["generalQuery"])
    for k, val in ref.items():
        actual = x[k]
        if k == "cosine":
            val = val[:512]
        if k == "allow":
            eq(actual, val)
        else:
            np.testing.assert_allclose(actual, val, rtol=0, atol=1e-9, err_msg=k)
    for part in ("train", "test"):
        seq = x[part + "Tokens"]
        b = x[part + "Bounds"]
        if (
            len(seq) != 512
            or b.shape != (512, 3)
            or not (
                (np.diff(b, axis=1) > 0).all()
                and b.min() > 0
                and b.max() < seq.shape[1]
            )
        ):
            raise ValueError("Invalid clause boundaries")
    ix = v["testIndex"]
    eq(x["testRow"], (old["states"][ix, 0] == old["partialchoice"][ix]).astype(int))
    eq(x["maxDiff"], 0)
    eq(x["wrong"], x["active"][:, ::-1])
    eq(x["active"], x["restored"])
    eq(x["gated"], np.where(x["allow"][:, None, None], x["active"], x["base"][:, None]))
    if not (x["secondsPerPass"] > 0).all():
        raise ValueError("Missing elapsed time")
    suffix = single(train["Query"], test["Query"], y.prod(1))
    end = single(train["End"][:, 1], test["End"][:, 1], y.prod(1))
    scope = ref["cosine"] >= ref["threshold"]
    allow = np.column_stack(
        (
            x["allow"],
            scope[:512] & (suffix > 0),
            scope[:512] & (end > 0),
            np.ones(512, bool),
            np.zeros(512, bool),
        )
    )
    return {
        "allow": allow,
        "scope": scope,
        "suffix": suffix,
        "end": end,
        "roles": x["scores"],
    }


def report():
    v = io.load(p.DEST, PINS[8293])
    return {
        "run": 8296,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8273, 8274, 8293, 8294, 8295)],
        "arms": NAMES,
        "layout": "No test flags. The first gate was applied within the model, alternatives use the same two stored paths.",
    }, stack([predict(*load(j), v) for j in range(2)])


if __name__ == "__main__":
    io.save(DEST, *report())
