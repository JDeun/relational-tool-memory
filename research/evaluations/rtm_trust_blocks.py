"""R1231. Re-estimate trust at three non-overlapping observation checkpoints."""

import numpy as np
import rtm_trust_restart as study
import torch

surf, plan, digest, root, b = study.surf, study.plan, study.digest, study.root, study.b
CUTS = (16, 32, 48)
PATH = root / "rtm-autoresearch-1231-blocks.json.gz"


def split(h, cut):
    start = h[0, : cut - 1]
    survive = np.r_[1.0, np.cumprod(1 - start)]
    mass = survive[:-1] * start
    assert 0 < mass.sum() < 1
    rates = np.stack([h, h, h])
    rates[1, 0, : cut - 1] = 0
    rates[2, 0, : cut - 1] = mass / mass[::-1].cumsum()[::-1]
    assert rates[2, 0, cut - 2] == 1
    return rates, np.array([survive[-1], mass.sum()])


def block(args, h, ref, cut):
    first, prior, rows, error = args
    rates, prob = split(h, cut)
    end = cut + 16
    ledger = dict(zip(ref["steps"], ref["replies"], strict=True))
    ev = np.empty((3, end))
    joint = plan.policy.age.filter_age(
        first, prior, rows[:end], ledger, error, rates, evidence_out=ev
    )
    odds = prob[:, None] * np.cumprod(ev[1:] / ev[0], axis=1)
    mass = (odds[:, cut:, None, None] * joint[1:, cut:]).transpose(1, 0, 2, 3)
    np.testing.assert_allclose(mass.sum(1), joint[0, cut:], rtol=0, atol=1e-10)
    np.testing.assert_allclose(mass.sum(1), ref["joint"][cut:end], rtol=0, atol=1e-10)
    stop = next((t - cut for t in ledger if cut <= t < end), 16)
    return {"mass": mass.tolist(), "stop": stop}


def shifted(part, s, expire):
    a = np.asarray(part["mass"])
    scale = np.full(16, np.exp(16 * s))
    if expire:
        scale[part["stop"] :] = 1.0
    z = a[:, 0] + scale[:, None, None] * a[:, 1]
    return z / z.sum((1, 2), keepdims=True)


def aligned_signal(model, s):
    # R1214 exponentiated float32 directly. R1215 loaded its residuals as float64.
    return float(s) if model is not None else surf.applied(s)


def forecasts(data, aligned, source):
    output = {}
    for name, signals in aligned["signals"].items():
        for expire in (False, True):
            rows = []
            for i, rec in enumerate(source["paths"]):
                ref = rec["active"]
                pieces = [np.asarray(ref["joint"][:16])]
                for j, cut in enumerate(CUTS):
                    slot = surf.baseline.trial.data.ORDER.index(("active", cut))
                    s = aligned_signal(aligned["model"], signals[i][slot])
                    part = data[i][j]
                    z = shifted(part, s, expire)
                    q, r = study.project(z)
                    original = aligned["paths"][f"active_{cut}"][i][name]["C"]
                    stop = part["stop"] if expire else 16
                    for k, v in (("p", q), ("r", r)):
                        np.testing.assert_allclose(
                            v[:stop], original[k][:stop], rtol=0, atol=1e-10
                        )
                    np.testing.assert_allclose(
                        z[stop:],
                        np.asarray(ref["joint"])[cut + stop : cut + 16],
                        rtol=0,
                        atol=1e-10,
                    )
                    pieces.append(z)
                rows.append(np.concatenate(pieces))
            for i, t in enumerate(source["firstDifference"]["active"]):
                np.testing.assert_allclose(
                    rows[2 * i][:t], rows[2 * i + 1][:t], rtol=0, atol=1e-10
                )
            output[name + ("_until_check" if expire else "_block")] = np.stack(
                rows
            ).tolist()
    return output


def prepare():
    source, _ = study.inputs()
    entries, key = plan.more.trial.load()
    assert key == plan.more.SOURCE
    rates, trained = plan.price.base.learn()
    assert trained == b.fresh.read(plan.price.PATH)["training"]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    data = [None] * 128
    for i, v in enumerate(plan.more.trial.versions):
        blockid, lane = divmod(i, 8)
        side, family = divmod(lane, 4)
        with plan.more.trial.rep.active(v):
            for j, (_, args, _) in enumerate(
                plan.price.paths(weights, entries[str(v)], family, 1)
            ):
                idx = ((blockid * 4 + family) * 8 + j) * 2 + side
                ref = source["paths"][idx]["active"]
                data[idx] = [block(args, rates[3], ref, cut) for cut in CUTS]
        print(v, flush=True)
    direct = surf.baseline.link(None, surf.DIRECT)
    return {
        "run": 1231,
        "source": study.trial.test.prev.LOCK,
        "direct": surf.DIRECT,
        "data": data,
        "forecasts": forecasts(data, direct, source),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
