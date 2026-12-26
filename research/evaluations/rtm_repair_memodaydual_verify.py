"""R8538. Verify writes, recovery, paired decisions and candidate-only diagnostics."""

import numpy as np
import rtm_repair_memodaydual_data as data
from rtm_repair_memodaycontext_verify import audit
from rtm_repair_memodaydual_math import check as numeric
from rtm_repair_memodaydual_policy import scores
from rtm_repair_memodaydual_recount import check, effects


def diagnostics(raw, pair):
    """Post-hoc two-candidate readout for methods already given both days."""
    dual = scores(raw)
    full = np.concatenate([raw["logits"][:, :3], dual[:, :3], dual[:, 5:]], axis=1)
    chosen = np.take_along_axis(full, pair[None, None, None, :, :], axis=-1)
    # np.argmax over the full vocabulary selects the smallest day at ties.
    a, b = pair.T
    first = chosen[..., 0]
    second = chosen[..., 1]
    answer = np.where(first > second, a, np.where(first < second, b, np.minimum(a, b)))
    spread = first - second
    d = raw["dual_direction"][:, 0].astype(np.float64)
    d -= d.mean(1, keepdims=True)
    values = np.linalg.svd(d, compute_uv=False) ** 2
    concentration = values[:, 0] / np.maximum(values.sum(1), 1e-20)
    return answer, concentration, np.abs(spread[:, 3] - spread[:, -1]).mean((1, 2))


def verify(raw, orders, public, pred):
    i = np.arange(120)
    sample = (i * 256 // 120) * 32 + i % 32
    details = audit(raw, orders, pred[:, :13], sample=sample)
    details.update(numeric(raw, orders, public))
    x = scores(raw)
    np.testing.assert_array_equal(x.argmax(-1), pred[:, 13:])
    np.testing.assert_array_equal(raw["dual_restored"].argmax(-1), pred[:, 13])
    width = raw["h"].shape[1]
    np.testing.assert_array_equal(raw["dual_params"], np.full((3, 3), 24 * width))
    for j in range(3):
        for path in data.PATHS:
            n = sum(v.size for k, v in raw.items() if k.startswith(f"j{j}_{path}_"))
            if n != 24 * width:
                raise ValueError("Vector path budget changed")
    if raw["dual_loss"].shape != (3, 3, 384) or (raw["dual_seconds"] <= 0).any():
        raise ValueError("Invalid training traces")
    if (
        raw["dual_norm"].shape != (3, 2, 120)
        or raw["dual_live"].shape != (3, 2, 120, 8)
        or (raw["dual_norm"] <= 0).any()
    ):
        raise ValueError("Incomplete native checks")
    expected = x[:, :2].reshape(3, 2, 8192, 8)[:, :, sample]
    actual_error = np.abs(raw["dual_live"] - expected).max(axis=(2, 3))
    general = raw["dual_general"]
    if (
        actual_error.max() > 0.003
        or general.shape != (3, 120, 4)
        or general[:, :, 0].max() > 0.003
    ):
        raise ValueError("Invalid native or disabled check")
    if (raw["dual_wrongNorm"] <= 0).any():
        raise ValueError("Corruption had no effect on the edit")
    restricted, pc, margin = diagnostics(raw, orders["test"])
    details.update(
        dualNativeError=actual_error,
        dualDisabled=general[:, :, 0].max(1),
        dualForcedKL=general[:, :, 1].mean(1),
        dualForcedSwitch=(general[:, :, 2] != general[:, :, 3]).mean(1),
        dualChanged=(raw["dual_wrong"].argmax(-1) != pred[:, 13]).sum((1, 2)),
        dualRestored=(raw["dual_restored"].argmax(-1) == pred[:, 13]).sum((1, 2)),
        dualCost=raw["dual_seconds"],
        dualParams=raw["dual_params"],
        pcShare=pc,
        interactionMargin=margin,
    )
    return details, restricted


def report():
    public, orders, one, two, policy, grade = map(data.read, range(8532, 8538))
    pred = policy["prediction"]
    recount = check(public, orders, pred)
    np.testing.assert_allclose(
        recount, grade["rate"][:, [1, 0], :].transpose(1, 0, 2), atol=1e-13, rtol=0
    )
    changes = effects(pred, grade["target"], orders["test"])
    for comparison, arm in (("scalar", 0), ("additive", 18)):
        np.testing.assert_array_equal(
            changes[comparison + "Fixed"] - changes[comparison + "Harmed"],
            grade["counts"][:, :, 1, 13] - grade["counts"][:, :, 1, arm],
        )
    values = [verify(r, orders, public, pred[j]) for j, r in enumerate((one, two))]
    detail = {k: np.stack([rec[k] for rec, _ in values]) for k in values[0][0]}
    restricted = pred.copy()
    methods = [0, 1, 2, 13, 14, 15, 18]
    restricted[:, :, methods] = np.stack([v for _, v in values])
    upper = check(public, orders, restricted)[:, :, methods]
    if (upper < recount[:, :, methods] - 1e-12).any():
        raise AssertionError("Cannot lose a correct date by masking invalid days")
    return {
        "run": 8538,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8532, 8538)],
        "models": data.MODELS,
        "restrictedArms": [data.ARMS[j] for j in methods],
        "layout": "Recount overall and paired by model and method. Numeric checks compare the state difference, directions, sample writes and all edit changes. Other arrays use model and seed first. Descriptive restricted rates keep only the two public candidate days for seven complete readouts. pcShare is the first component share of centered test directions. interactionMargin is absolute change in the difference of candidate scores from additive to joint. Diagnostics do not affect adoption.",
    }, dict(
        detail,
        **changes,
        recount=recount,
        restricted=upper,
        adopt=np.array(grade["internal"].all()),
    )


if __name__ == "__main__":
    data.io.save(data.file(8538, "verify"), *report())
