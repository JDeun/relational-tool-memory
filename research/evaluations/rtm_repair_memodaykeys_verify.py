"""R8545. Check native softmax, independent mass reconstruction and decisions."""

import numpy as np
import rtm_repair_memodaykeys_data as data
from rtm_repair_memodaycontext_verify import audit
from rtm_repair_memodaykeys_math import check as numeric
from rtm_repair_memodaykeys_recount import check, effects


def signed_mass(mass):
    """For opposite keys, sqrt(pA)+sqrt(pB)=1 and pText <= 1/2."""
    z = np.asarray(mass, dtype=np.float64)
    if z.ndim != 5 or z.shape[-1] != 3 or not np.isfinite(z).all() or (z < 0).any():
        raise ValueError("Invalid three-way allocation")
    total = z[..., 1] + z[..., 2]
    identity = np.abs(np.sqrt(z[..., 1]) + np.sqrt(z[..., 2]) - 1)
    if (
        (total < 0.5 - 1e-6).any()
        or identity.max() > 1e-5
        or np.abs(z.sum(-1) - 1).max() > 1e-5
    ):
        raise ValueError("Inconsistent opposite-key probabilities")
    return {
        "minMemory": total.min(axis=(2, 3)),
        "signedError": identity.max(axis=(2, 3)),
    }


def verify(raw, public, orders, pred):
    row = np.arange(120)
    sample = (row * 256 // 120) * 32 + row % 32
    details = audit(raw, orders, pred[:, :13], sample=sample)
    details.update(numeric(raw, orders, public))
    details.update(signed_mass(raw["mass"]))
    width = raw["h"].shape[1]
    g, d = raw["k0_internal_U"].shape[1:]
    budget = 8 * width + 16 * g * d
    np.testing.assert_array_equal(raw["attn_params"], np.full((3, 3), budget))
    for seed in range(3):
        for path in data.PATHS:
            if (
                sum(v.size for k, v in raw.items() if k.startswith(f"k{seed}_{path}_"))
                != budget
            ):
                raise ValueError("Parameter mismatch")
    if raw["attn_loss"].shape != (3, 3, 384) or (raw["attn_seconds"] <= 0).any():
        raise ValueError("Invalid training traces")
    x = raw["attn_logits"]
    np.testing.assert_array_equal(x.argmax(-1), pred[:, 13:16])
    for arm, name in (
        (16, "noEpisode"),
        (17, "noRelation"),
        (18, "swapKV"),
        (19, "swapValues"),
        (20, "equalKeys"),
        (22, "halfPrior"),
    ):
        np.testing.assert_array_equal(raw["attn_" + name].argmax(-1), pred[:, arm])
    mass = raw["mass"][:, 0]
    choice = mass[..., 1:].astype(np.float64).mean(axis=2).argmax(-1)
    np.testing.assert_array_equal(orders["test"].T[choice], pred[:, 21])
    np.testing.assert_array_equal(raw["attn_restored"], x[:, 0])
    np.testing.assert_array_equal(raw["attn_restored"].argmax(-1), pred[:, 13])
    if (
        raw["attn_live"].shape != (3, 2, 120, 8)
        or raw["liveMass"].shape != (3, 120, mass.shape[2], 2)
        or (raw["externalNorm"] <= 0).any()
    ):
        raise ValueError("Missing native forward controls")
    expected = x[:, :2].reshape(3, 2, 8192, 8)[:, :, sample]
    live = np.abs(raw["attn_live"] - expected).max(axis=(2, 3))
    weight = np.abs(raw["liveMass"] - mass[:, sample // 32, :, 1:]).max(axis=(1, 2, 3))
    swap = np.abs(raw["attn_swapKV"] - x[:, 0]).max(axis=(1, 2, 3))
    gen = raw["attn_general"]
    if gen.shape != (3, 120, 4) or (gen[:, :, :2] < 0).any():
        raise ValueError("Invalid ordinary controls")
    if max(live.max(), weight.max(), swap.max(), gen[:, :, 0].max()) > 0.003:
        raise ValueError("Native, disabled or permutation check failed")
    details.update(
        nativeKVError=live,
        nativeMassError=weight,
        swapError=swap,
        swapChanges=(pred[:, 18] != pred[:, 13]).sum((1, 2)),
        kvDisabled=gen[:, :, 0].max(1),
        kvForcedKL=gen[:, :, 1].mean(1),
        kvForcedSwitch=(gen[:, :, 2] != gen[:, :, 3]).mean(1),
        kvChanged=(raw["attn_wrong"].argmax(-1) != pred[:, 13]).sum((1, 2)),
        kvRestored=(raw["attn_restored"].argmax(-1) == pred[:, 13]).sum((1, 2)),
        kvCost=raw["attn_seconds"],
        kvParams=raw["attn_params"],
        weight=mass.mean((1, 2)),
        keySeparation=np.abs(mass[..., 1] - mass[..., 2]).mean((1, 2)),
    )
    return details


def report():
    public, orders, one, two, policy, grade = map(data.read, range(8539, 8545))
    pred = policy["prediction"]
    recount = check(public, orders, pred)
    np.testing.assert_allclose(
        recount, grade["rate"][:, [1, 0], :].transpose(1, 0, 2), atol=1e-13, rtol=0
    )
    changes = effects(pred, grade["target"], orders["test"], grade["rows"])
    for name, arm in (
        ("scalar", 0),
        ("swapValues", 19),
        ("equalKeys", 20),
        ("massChoice", 21),
    ):
        np.testing.assert_array_equal(
            changes[name + "Fixed"] - changes[name + "Harmed"],
            grade["counts"][:, :, 1, 13] - grade["counts"][:, :, 1, arm],
        )
    np.testing.assert_array_equal(changes["correctBoth"], grade["counts"][:, :, 0, 13])
    records = [verify(raw, public, orders, pred[j]) for j, raw in enumerate((one, two))]
    detail = {k: np.stack([r[k] for r in records]) for k in records[0]}
    return {
        "run": 8545,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8539, 8545)],
        "models": data.MODELS,
        "layout": "Recount overall and paired by model and arm. Native checks include a full last-query attention with two additional K/V pairs and the external projection write. Weight order is text, individual, supplier. Key validation checks independent NumPy recreation of all three readers. Counts and rates use model and seed first. MinMemory is minimum combined attention paid to the two added values across all prompts and heads per seed and fitted path.",
    }, dict(detail, **changes, recount=recount, adopt=np.array(grade["internal"].all()))


if __name__ == "__main__":
    data.io.save(data.file(8545, "verify"), *report())
