"""R7010. Joint calibration against equally trained direct readers."""

import numpy as np
import rtm_repair_commonflip_score as previous
import rtm_repair_roletrust_policy as policy

src = policy.src
io, PINS = policy.io, policy.PINS
LOCK = "365643e5769f8ff92af3a0df9b223a2398cefb1d7200801df3029ce294146a37"
COMMIT = "2f0feda40b290c60f0656606f5cb72020e608ffc"
DEST = policy.file(7010, "score")


def screen(rate, brier, pair, passed):
    if (
        pair.shape != (64, 2)
        or (pair[:, 0] == pair[:, 1]).any()
        or not np.isin(pair, np.arange(8)).all()
    ):
        raise ValueError("Invalid panel")
    k = policy.prior.C.tolist().index(0.3)

    def margin(keep):
        avg = rate[k, 0][..., keep].mean(-1)
        return np.stack(
            [avg[:, 7] - avg[:, 1], avg[:, 7] - avg[:, policy.DIRECT].max(-1)]
        )

    gain, gap = margin(np.ones(64, bool))
    leave = np.stack([margin((pair != j).all(1)) for j in range(8)])
    mean = rate.mean(-1)
    role = brier.mean(-1)
    extra = mean[k, 0, :, 7] - mean[k, 1:, :, 7].max(0)
    clean = mean[0, 0, :, 7] - mean[0, 0, :, 1]
    drop = role[k, 0, :, 1] - role[k, 0, :, 7]
    improved = (
        passed
        & (gain >= 0.005 - 1e-12)
        & (clean >= -0.005 - 1e-12)
        & (drop >= 0.02 - 1e-12)
    )
    unique = passed & (gap >= 0.01 - 1e-12) & (leave[:, 1].min(0) > 1e-12)
    return {
        "mean": mean,
        "loss": role,
        "gain": gain,
        "clean": clean,
        "drop": drop,
        "gap": gap,
        "extra": extra,
        "leave": leave,
        "improved": improved,
        "unique": unique,
        "weakening": extra >= 0.005 - 1e-12,
    }


def evaluate(panel, p, keys):
    reference = io.load(policy.prior.DEST, PINS[7006])
    np.testing.assert_array_equal(p["grid"], reference["grid"])
    joint = io.load(previous.DEST, PINS[7007])["joint"]
    law = io.load(previous.live.old.base.echo.DEST, PINS[6926])
    pair, side, lang, version = keys
    np.testing.assert_array_equal(pair, panel["pair"])
    hit = previous.live.old.base.ticket(p["choice"], side, panel["pathSign"], law["mu"])
    rate = np.einsum("crpg,gpbmt->crbmt", joint, hit)
    truth = np.where(np.arange(2)[:, None] == side, 1, -1)
    diff = (p["role"] - truth[:, None, None, :, None]) / 2
    error = (diff**2).mean((3, 4, 5)) @ np.array([2 / 7, 5 / 7])
    brier = np.einsum("crg,bmgt->crbmt", joint.sum(2), error)
    out = {"rate": rate, "brier": brier, "side": side, "lang": lang, "version": version}
    out.update(screen(rate, brier, pair, p["passed"]))
    return out


def metadata(n, reg, inputs, lock, commit):
    return {
        "run": n,
        "registration": reg,
        "sources": [PINS[i] for i in (6926, 7006, 7007, *inputs)],
        "freeze": lock,
        "commit": commit,
        "methods": policy.METHODS,
        "rules": policy.prior.RULES,
        "layout": "Rate and role Brier by c from R7006, rule, model, reader, ticket. Gain and drop compare reader 7 to 1 for c=.30 under calibrated path reliability. Clean uses c=0. Gap compares reader 7 to the best no-write control. Extra compares path attenuation to the better of naive and neutral within 7. Leave by omitted operation, comparator (1 or best direct), model.",
    }


def report():
    if PINS[7009] != LOCK:
        raise ValueError("Changed policy")
    out = evaluate(
        io.load(src.DEST, PINS[7000]), io.load(policy.DEST, LOCK), src.keys()
    )
    old = io.load(previous.DEST, PINS[7007])
    np.testing.assert_allclose(
        out["rate"][:, :, :, :7], old["rate"], rtol=0, atol=1e-12
    )
    return metadata(7010, policy.REG, (7000, 7009), LOCK, COMMIT), out


if __name__ == "__main__":
    io.save(DEST, *report())
