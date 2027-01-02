"""R6970. Condition memory semantics on controlled calibration outcomes."""

import numpy as np
import rtm_repair_agepairs_policy as age
import rtm_repair_anchorway_data as src
import rtm_repair_dispatch_policy as text

io, PINS = src.io, src.PINS
read = age.flip.read
decode = age.flip.frozen.decode
DEST = src.file(6970, "policy")


def judge(values, role, d, h):
    return age.expected_sign(values, role, d, (1 - h) / 2)


def predictions(run, params, routes):
    def features(key, repeat):
        plane = np.repeat(run[key + "Plane"], repeat, axis=0)
        head = np.repeat(decode(run[key + "Hidden"], params), repeat, axis=0)
        return np.column_stack([plane, head[:, 2]]), head

    raw, head = features("add", 1)
    off, base = features("off", 4)
    blank, _ = features("blank", 8)
    i = np.arange(1024)
    d, u, z = read.layer.rows(64).T
    exact = np.column_stack([u, u * z])
    logit = run["routeLogits"]
    margin = logit[:, :, 0] - logit[:, :, 1]
    choice = np.sign(margin - margin[:, ::-1])
    lexical = np.sign(text.lexical(routes.ravel()))

    def paired(x, reverse=True):
        other = x[i ^ (14 if reverse else 12)]
        bits = np.sign(x[:, :2] + (-1 if reverse else 1) * other[:, :2])
        return bits, (x[:, 2] - other[:, 2]) / 2

    original = paired(raw)
    off_read = paired(off)
    blank_read = paired(blank)
    reference = (np.sign(head[:, :2] - base[:, :2]), head[:, 2])

    def scenario(h):
        # Flipping z at a fixed d,u changes only the second channel at
        # write time. Decode the same sign convention on the receiving end.
        modified = raw[i ^ int(h < 0)]
        bits, r = paired(modified)
        bits[:, 1] *= -1 if h < 0 else 1
        variants = [
            (bits, r),
            original,
            paired(raw, False),
            off_read,
            reference,
            original,
            original,
            (np.column_stack([u, np.zeros_like(u)]), np.zeros_like(u)),
            (exact, r),
            (exact, off_read[1]),
            (exact, blank_read[1]),
            (exact, np.repeat(choice.ravel(), 8)),
            (exact, np.repeat(lexical, 8)),
        ]
        signs, roles = (np.stack(xs) for xs in zip(*variants, strict=True))
        flat = judge(signs, roles, d, h)
        flat[5] = judge(*original, d, 1)
        flat[6] = judge(*original, d, 0)
        flat[7] = u
        return flat, signs.astype(np.int8), roles

    return tuple(
        np.stack(group, axis=1)
        for group in zip(*(scenario(h) for h in (-1, 0, 1)), strict=True)
    )


def physical(run, params, flat):
    first = np.arange(64) * 16 + np.arange(64) % 8
    selected = np.column_stack([first, first ^ 14]).ravel()
    ids = np.stack([selected, selected ^ 1, selected])
    target = read.layer.rows(64)[ids]
    np.testing.assert_array_equal(run["physicalState"], target)
    planes = run["physicalPlane"].reshape(3, 64, 2, 2)
    values = decode(run["physicalHidden"], params).reshape(3, 64, 2, 3)
    signed = np.sign(planes[:, :, 0] - planes[:, :, 1])
    role = (values[:, :, 0, 2] - values[:, :, 1, 2]) / 2
    d = target[:, ::2, 0]
    score = judge(signed, role, d, 1)
    action = read.vote(score)
    expected = flat[0, 2, ids[:, ::2]]
    if run["ordinaryError"].shape != (6,):
        raise ValueError("Missing bypass")
    checks = np.array(
        [
            *[abs(x[2] - x[0]).max() for x in (planes, values, score)],
            np.sum(action[0] != action[2]),
            run["ordinaryError"].max(),
            np.sum(run["ordinaryFirst"] != run["ordinaryLast"]),
            np.sum(action[0] != action[1]),
            abs(expected - score).max(),
            np.sum(action != read.vote(expected)),
        ]
    )
    return checks, score


def report():
    data = io.load(src.DEST, PINS[6967])
    parent = io.load(read.DEST, PINS[6942])
    results = []
    for n, m in enumerate(src.MODELS, 6968):
        run = io.load(src.file(n, m), PINS[n])
        params = tuple(parent[m + k] for k in ("Center", "Scale", "Weight"))
        flat, bits, roles = predictions(run, params, data["route"])
        checks, scores = physical(run, params, flat)
        index = read.base.unpack(np.arange(1024)).astype(int)
        results.append((flat[..., index], bits, roles, checks, scores))
    score, sign, route, checks, replay = (
        np.stack(x) for x in zip(*results, strict=True)
    )
    if score.shape != (2, 13, 3, 2, 2, 2, 64, 2) or not all(
        np.isfinite(x).all() for x in (score, route, checks)
    ):
        raise ValueError("Invalid anchors")
    passed = (checks[:, [0, 1, 2, 4]].max(-1) <= 0.002) & (
        checks[:, [3, 5]].sum(-1) == 0
    )
    return {
        "run": 6970,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6942, 6967, 6968, 6969)],
        "methods": src.METHODS,
        "layout": "Model, method, inferred orientation -/0/+, display order, strong side, polarity, question, observed response. Flat decoded signs use original convention. Physical replay in cache orientation. Check layout as R6951.",
    }, {
        "score": score,
        "choice": read.vote(score),
        "sign": sign,
        "route": route,
        "checks": checks,
        "physical": replay,
        "passed": passed,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
