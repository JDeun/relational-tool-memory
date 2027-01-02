"""R6301. Independent geometry, permutation, score, decision and gate audits."""

import json

import numpy as np
import rtm_repair_scope_audit as audit
import rtm_repair_scope_reference as ref
from rtm_repair_stream_verify import close

score = audit.score
policy = score.policy
data = score.data
io = score.io
PINS = score.PINS
equal = np.testing.assert_array_equal


def check_controls(a, p, i, name, h):
    x = p["features"][i]

    def get(k):
        return p[name + "_" + k]

    logit = get("logisticCoef")
    train = a["train"]
    center = x[:48].mean(0)
    x = (x - center) / x[:48].std(0).clip(1e-8)
    design = np.column_stack([np.ones(96), x])
    f = 1 / (1 + np.exp(-design[:48] @ logit))
    close(design[:48].T @ (f - (1 - train)) + np.r_[0, logit[1:]], np.zeros(6), 1e-8)
    close(p["logistic"][i], design[48:] @ logit)
    z = h[:, :, 0] - h[:, :, 1]
    features = np.column_stack([z[:, 0], z[:, 1], z[:, 0] - z[:, 1]])
    features -= features[:48].mean(0)
    features /= np.linalg.norm(features[:48]) / np.sqrt(48)
    fit = get("ridgeCoef")
    residual = features[:48] @ fit[1:] + fit[0] - (1 - 2 * train)
    close(residual.sum(), 0, 1e-8)
    close(residual @ features[:48] + fit[1:], np.zeros(len(fit) - 1), 1e-8)
    close(features[48:] @ fit[1:] + fit[0], p["ridge"][i])
    close(
        p["semantic"][i, :, 8:],
        np.repeat(np.stack([p["logistic"][i], p["ridge"][i]])[None], 2, 0),
    )


def check_model(i, name, a, p, trust, links):
    v, u = policy.load_model(i, name)
    first = json.loads(data.file(6294 + i, name).read_text())
    last = json.loads(data.file(6296 + i, "apply-" + name).read_text())
    past = json.loads(data.previous.file(6284 + i, name).read_text())
    equal(first["depth"], 2 * first["blocks"] // 3)
    for item in (last, past):
        equal(item["revision"], first["revision"])
    for k in ("softcap", "prefix", "tokenIds"):
        equal(first["question"][k], past["question"][k])
    h = v["middle"][:384].astype(float).reshape(96, 2, 2, -1)
    anchors = v["middle"][384:480].reshape(12, 2, 2, 2, -1)
    shift = np.stack(ref.shifts(h, anchors, a["family"], a["train"]))
    np.testing.assert_allclose(shift, u["shift"], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(
        u["liveMiddle"], h[None, 48:, 0] + shift, rtol=1e-4, atol=0.001
    )
    if (
        np.linalg.norm(shift, axis=-1) > 0.100001 * np.linalg.norm(h[48:, 0], axis=-1)
    ).any():
        raise ValueError("Cap exceeded")
    general = v["logits"][-48:].reshape(24, 2, 2)
    close(general, u["ordinary"], 0.001)
    equal(general.argmax(-1), u["ordinary"].argmax(-1))
    check_controls(a, p, i, name, h)
    signs = 1 - 2 * links
    for seed in (0, 1):
        for arm, key in ((0, 0), (2, 1)):
            close(u["base"][seed, arm], u["written_logits"][key], 0.001)
        close(u["base"][seed, 1], v["logits"][:384].reshape(96, 2, 2, 2)[48:, 0], 0.001)
        diff = u["logits"][seed] - u["base"][seed, :, :, None, None]
        close(
            p["scores"][i, seed, :3],
            (diff * np.array([[1, -1], [-1, 1]])).sum((-1, -2)) / 2,
        )
        coeff = signs @ np.stack([trust[seed], 1 - trust[seed]])
        close(
            p["scores"][i, seed, 4:], p["semantic"][i, seed, 4:, :, None, None] * coeff
        )
        equal(
            p["choice"][i, seed, 3],
            np.broadcast_to(
                (p["semantic"][i, seed, 3] < 0)[:, None, None], (48, 4, 64)
            ),
        )

    # Reorder held rows only, with all view-aligned captures following the text.
    order = np.random.default_rng(630101).permutation(48)
    both = np.r_[np.arange(48), 48 + order]
    table = np.r_[np.arange(384).reshape(96, 4)[both].ravel(), np.arange(384, 528)]
    other = {**a, "family": a["family"][both], "current": a["current"][both]}
    raw = {k: val[table] for k, val in v.items()}
    write = {
        **u,
        "dot": u["dot"][both],
        "base": u["base"][:, :, order],
        "logits": u["logits"][:, :, order],
    }
    for k in ("ratios", "shift"):
        write[k] = u[k][:, order]
    changed = policy.predict(other, raw, write, trust, np.tile(signs, (48, 1, 1)))
    close(changed["scores"], p["scores"][i][:, :, order])


def check_receipts(old):
    # Recreate the held reference examples in memory only. No policy sees
    # these verification-only calls, including the unchosen counterfactuals.
    for side, m in enumerate((data.previous.notice, data.previous.stream)):
        n = 6258 if side == 0 else 6278
        p = (score.previous.first, score.previous.second)[side]
        t = (score.previous.policy.cal.first, score.previous.policy.cal.second)[side]
        z = io.load(p.DEST, PINS[n])
        y = io.load(t.DEST, PINS[n + 1])
        for step, table in (("probe", z["book"][-3:]), ("target", y["target"][-3:])):
            raw = np.asarray(
                [m.tools.call(f + 3, j, k, step) for f, j, k in np.ndindex(3, 2, 2)]
            ).reshape(3, 2, 2, 2)
            equal(raw, table)
            if step == "probe":
                for f, j, k in np.ndindex(3, 2, 4):
                    equal(raw[f, j, old["cases"][k, j]], z["receipts"][-3:][f, j, k])
    for j in (0, 1):
        remaining = old["cases"][:, 1 - j]
        equal(old["valid"][:, j], np.tile(remaining[:, None] == remaining, (6, 1, 1)))


def verify(a, p, y, stats):
    b = io.load(policy.previous.train.DEST, PINS[6274])
    old = io.load(score.previous.DEST, PINS[6290])
    check_receipts(old)
    equal(p["choice"], p["scores"] < 0)
    for i, name in enumerate(policy.NAMES):
        check_model(i, name, a, p, b["probability"][:, 0], old["cases"])
    law = audit.ref.mass(b["test"])
    close(law, old["law"])
    expected = audit.ref.expected(y["topic"], old["cases"], p["choice"], law)
    close(expected, y["success"])
    close(stats["recovery"][0], expected[:, :, 0].mean((2, 3)))
    equal(stats["recovery"][0], stats["recovery"][2])
    equal(np.sort(y["pairs"].ravel()), np.arange(48))
    for f in range(6):
        equal(y["family"][y["pairs"][4 * f : 4 * f + 4]], np.full((4, 2), f))
    equal(y["topic"][y["pairs"]], np.tile([0, 1], (24, 1)))
    for i, j in np.ndindex(2, 2):
        response = p["semantic"][i, j] < 0
        hits = (response == y["topic"]).sum(-1)
        both = np.zeros(len(hits), int)
        for l, r in y["pairs"]:
            both += (~response[:, l]) & response[:, r]
        equal(hits, y["hits"][i, j])
        equal(both, y["paired"][i, j])
        payoff = expected[i, j].mean((-1, -2))
        overall = payoff.mean(-1)
        local = payoff[:, y["pairs"].ravel()].reshape(len(hits), 6, 8).mean(-1)
        close(overall, y["pooled"][i, j])
        close(local, y["tools"][i, j])
        gain = overall[0] - overall
        risk = (local - local[0]).max(-1)
        checks = [
            hits[0] - hits[1] >= 2,
            both[0] - both[1] >= 2,
            gain[1] + 1e-12 >= 0.01,
            risk[1] <= 0.03 + 1e-12,
            gain[2] >= -1e-12,
            gain[3] + 1e-12 >= 0.03,
            gain[4:].min() + 1e-12 >= 0.01,
            risk[4:].max() <= 0.02 + 1e-12,
        ]
        equal(checks, y["checks"][i, j])
        equal(all(checks[:5]), y["passed"][i, j])
        equal(all(checks), y["distinct"][i, j])


def main():
    saved = []
    for n, m in ((6293, data), (6298, policy), (6299, score), (6300, audit)):
        x = io.load(m.DEST, PINS[n])
        computed = m.report()[1]
        if x.keys() != computed.keys():
            raise ValueError("Missing data")
        for k, v in x.items():
            if v.dtype.kind == "f":
                close(v, computed[k], 1e-9)
            else:
                equal(v, computed[k])
        saved.append(x)
    verify(*saved)
    print(
        "Verified decisions",
        saved[1]["choice"].size,
        "passed",
        saved[2]["passed"].sum(),
        "distinct",
        saved[2]["distinct"].sum(),
    )


if __name__ == "__main__":
    main()
