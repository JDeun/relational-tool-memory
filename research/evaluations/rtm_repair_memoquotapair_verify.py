"""R8055. Replay both encoders on the same records and audit paired gains."""

import numpy as np
import rtm_repair_memoquotaact_verify as decisions
import rtm_repair_memoquotause_verify as usage


def _diagnostics(d, y, checks):
    """Reconstruct arm comparisons and conditional rates in integer mass units."""
    mass = np.rint(d["weight"][64:] * 256).astype(int)
    actions = y["direct"]
    rows = np.arange(64, 128)[:, None]
    approved = d["allowed"][rows, actions[..., 0], actions[..., 1] - 1]
    exact = (actions == d["target"][rows]).all(-1)
    table = np.stack((approved, exact), axis=-1)
    counts = np.einsum("r,mra->ma", mass, checks[..., 1])
    out = {
        "paired": (counts[:, :1] - counts) / 256,
        "vsTable": (counts[:, :1] - mass @ exact) / 256,
        "restored": (y["pred"][:, :, 0] == y["pred"][:, :, 8]).all((1, 2)),
    }
    for field, n in (("reliability", 2), ("mode", 4)):
        by_group = mass * (d[field][64:] == np.arange(n)[:, None])
        totals = by_group.sum(axis=1)[:, None, None]
        out["by" + field.capitalize()] = (
            np.einsum("gr,mrac->mgac", by_group, checks) / totals
        )
        out["tableBy" + field.capitalize()] = (
            np.einsum("gr,rac->gac", by_group, table) / totals
        )
    return out


def verify(old_d, old_y, old_z, d, y, z):
    if old_d.keys() != d.keys():
        raise ValueError("Changed R8041 data fields")
    for key in old_d:
        np.testing.assert_array_equal(old_d[key], d[key], strict=True, err_msg=key)
    np.testing.assert_array_equal(old_y["direct"], y["direct"], err_msg="direct")
    np.testing.assert_array_equal(
        old_y["pred"][:, :, 1:3], y["pred"][:, :, 1:3], err_msg="off and text"
    )
    old = decisions.verify(old_d, old_y, old_z)
    out = decisions.verify(d, y, z)
    conditional = usage.verify(
        d, y, {k.removeprefix("use_"): v for k, v in z.items() if k.startswith("use_")}
    )
    out.update({"use_" + k: v for k, v in conditional.items()})
    out.update(_diagnostics(d, y, out["checks"]))

    # A win and loss with the same mass cancel before applying the 5-point gate.
    delta = out["checks"][:, :, 0, 1].astype(int) - old["checks"][:, :, 0, 1]
    units = delta @ np.rint(d["weight"][64:] * 256).astype(int)
    out["gain"] = units / 256
    out["improve"] = out["pass"] & out["use_pass"] & (units * 100 >= 5 * 256)
    for key, expected in out.items():
        decisions._check(z[key], expected, key)
    return out


def report(*, save=False):
    import rtm_repair_memoquotapair_data as p

    old_d = p.io.load(p.base.DEST, p.PINS[8041])
    old_y = p.io.load(p.base.file(8044, "policy"), p.PINS[8044])
    old_z = p.io.load(p.base.file(8045, "score"), p.PINS[8045])
    d = p.io.load(p.DEST, p.PINS[8050])
    y = p.io.load(p.file(8053, "policy"), p.PINS[8053])
    z = p.io.load(p.file(8054, "score"), p.PINS[8054])
    result = verify(old_d, old_y, old_z, d, y, z)
    meta = {
        "run": 8055,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8041, 8044, 8045, 8050, 8053, 8054)],
        "layout": "Check identical inputs, direct actions and frozen controls. Replay regional approvals and counterfactual groups. Grade per-model improvement using paired integer mass, mechanism and conditional history use.",
    }
    if save:
        p.io.save(p.file(8055, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
