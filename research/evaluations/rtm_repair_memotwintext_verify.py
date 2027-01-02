"""R8340. Independently recover the training targets, both branches and all readers."""

import numpy as np
import rtm_repair_memotwintext_policy as p
from rtm_repair_memotwin_bound import audit
from rtm_repair_memotwintext_check import check

io, PINS = p.io, p.PINS
DEST = p.file(8340, "verify")
_RULES = np.unpackbits(
    np.array([15, 240, 51, 204, 85, 170, 102, 153], np.uint8)[:, None],
    axis=1,
    bitorder="little",
)
eq = np.testing.assert_array_equal


def _states(bits):
    old, new, left, right, amount = bits.transpose(2, 0, 1)
    state = 4 * amount + 2 * (old != new) + (left != right)
    eq(np.sort(state), np.tile(np.arange(8), (128, 1)))
    return state


def _labels(v, prior):
    bits = v["bits"][:128]
    eq(prior["x"][:128, :, :5], 2 * bits - 1)
    order = _states(bits).argsort(axis=1)
    known = np.take_along_axis(prior["keep"], order, axis=1)
    eq(known.sum(axis=1), 7)
    observed = np.take_along_axis(v["train"], order, axis=1)
    conflict = (observed[:, None] != _RULES) & known[:, None]
    consistent = ~conflict.any(axis=2)
    eq(consistent.sum(axis=1), 1)
    label = consistent.argmax(axis=1)
    eq(np.bincount(label, minlength=8), 16)
    eq(prior["trainLabel"], label)
    return np.eye(8)[label]


def _unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norm == 0, 1.0, norm)


def _text_kernel(conditions):
    # Build an explicit count matrix using only the training vocabulary.
    def grams(text):
        for n in (2, 3, 4):
            for offset in range(len(text) - n + 1):
                yield text[offset : offset + n]

    vocab = {g for s in conditions[:128] for g in grams(s)}
    index = {g: j for j, g in enumerate(sorted(vocab))}
    counts = np.zeros((256, len(index)), dtype=np.float64)
    for row, text in enumerate(conditions):
        for item in grams(text):
            if item in index:
                counts[row, index[item]] += 1
    features = _unit(counts)
    return features @ features[:128].T


def _ridge(kernel, labels):
    n = len(labels)
    system = kernel[:n].copy()
    system.flat[:: n + 1] += 0.1
    factor = np.linalg.cholesky(system)
    dual = np.linalg.solve(factor.T, np.linalg.solve(factor, labels))
    return kernel[n:] @ dual


def _scores(x, prior, v):
    labels = _labels(v, prior)
    repeated = np.repeat(labels, 8, axis=0)
    kernels = []
    for feature in ("Mean", "Query"):
        tr = _unit(x["train" + feature].astype(float).reshape(1024, -1))
        te = _unit(x["test" + feature].astype(float).reshape(1024, -1))
        center = tr.mean(0)
        train, test = _unit(tr - center), _unit(te - center)
        kernels.append(np.vstack((train @ train.T, test @ train.T)))
    out = np.empty((128, 8, 7, 8))
    for j, kernel in enumerate([(kernels[0] + kernels[1]) / 2, *kernels]):
        out[:, :, j] = _ridge(kernel, repeated).reshape(128, 8, 8)
    out[:, :, 3] = _ridge(_text_kernel(v["conditions"]), labels)[:, None]
    distance = np.count_nonzero(v["episode"][:, None] != _RULES, axis=2)
    out[:, :, 4] = -distance[:, None]
    out[:, :, 5] = distance[:, None]
    out[:, :, 6] = _unit(x["testQuery"].astype(float)) @ prior["slot_query.weight"].T
    return out


def _branches(x, prior, v, gate, a, j):
    expected = _scores(x, prior, v)
    stored = a["scores"][j]
    np.testing.assert_allclose(stored, expected, atol=1e-8, rtol=0)
    eq(stored[:, :, 0], x["testScores"])
    states = _states(v["bits"][128:])
    eq(states, gate["states"])
    bound = audit(v["episode"])
    eq(bound["choice"], gate["treechoice"])
    eq(bound["support"], gate["treesupport"])
    eq(bound["near"], gate["treenear"])
    code = np.column_stack(
        (v["language"][128:], v["episode"], v["bits"][128:].reshape(128, -1))
    )
    _, inverse = np.unique(code, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    eq(inverse, x["inverse"])
    eq(np.bincount(inverse), 4)
    raw, bare = x["testLogits"], x["testBase"]
    blind = x["blindLogits"][inverse]
    output = np.empty((128, 2, 8, 13), bool)
    for answer in (0, 1):
        # Compare binary logits directly. Equal logits select zero.
        paths = raw[:, :, [answer, 3 + answer, 5, 6 + answer]]
        output[:, answer, :, :4] = paths[..., 1] > paths[..., 0]
        output[:, answer, :, 4] = blind[:, :, answer, 1] > blind[:, :, answer, 0]
        output[:, answer, :, 5] = bare[..., 1] > bare[..., 0]
        valid = bound["support"] & (_RULES.T[bound["choice"]] == answer)
        eq(valid, gate["treeone"][:, answer])
        for i in range(128):
            # Compare the two eligible scores, resolving ties by smaller ID.
            lo, hi = np.flatnonzero(valid[i])
            values = stored[i]
            rule = np.where(values[..., hi] > values[..., lo], hi, lo)
            eq(rule, a["rule"][j, i, answer])
            output[i, answer, :, 6:] = _RULES[rule, states[i, :, None]]
    eq(output[..., 0], gate["one"][j])
    eq(output[..., 4], gate["blind"][j])
    eq(output, a["actions"][j])
    return output


def verify(x, prior, v, gate, a, z, score, j):
    actions = _branches(x, prior, v, gate, a, j)
    keep = z["keep"]
    eq(keep, gate["states"] != gate["treechoice"][:, None])
    eq(keep.sum(1), 7)
    eq(z["target"][~keep], z["reply"])
    eq(_RULES[z["rule"][:, None], gate["states"]], z["target"])
    eq(z["near"], z["rule"] == gate["treenear"])
    chosen = actions[np.arange(128), z["reply"]]
    actual = chosen[keep].reshape(128, 7, 13)
    expected = z["target"][keep].reshape(128, 7, 1)
    success = (actual == expected).all(axis=1)
    eq((chosen[:, :, 2] == z["target"]).all(axis=1), z["success"][j, :, 0])
    eq(success[:, 0], z["success"][j, :, 2])
    eq(success[:, 4], z["success"][j, :, 1])
    result = {k: val[j] for k, val in score.items()}
    eq(success, result["success"])
    return {"success": success, **check(success, z["group"], z["near"], result)}


def report():
    import rtm_repair_memotwintext_score as scoring

    v = io.load(p.p.DEST, PINS[8332])
    gate = io.load(p.h.DEST, PINS[8335])
    a = io.load(p.DEST, PINS[8338])
    z = io.load(p.p.file(8336, "score"), PINS[8336])
    score = io.load(scoring.DEST, PINS[8339])
    out = [verify(*p.h.raw(j), v, gate, a, z, score, j) for j in range(2)]
    return {
        "run": 8340,
        "registration": p.REG,
        "sources": [
            PINS[n] for n in (8240, 8241, 8332, 8333, 8334, 8335, 8336, 8338, 8339)
        ],
        "layout": "Recover training rules, verify all thirteen readers for both replies, then check seven unseen states and paired intervals.",
    }, p.h.stack(out)


if __name__ == "__main__":
    io.save(DEST, *report())
