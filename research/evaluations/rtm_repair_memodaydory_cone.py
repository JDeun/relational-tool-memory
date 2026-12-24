"""Two-address bounded GDP edits. Freeze a construction for every sign request."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_epoch as ep
import torch
from rtm_repair_memodaydory_model import unit

REG = "5e630f5baf6dcdc49a168e80fc382864746ae32f"
EPOCH = "808599dfea5904cf45d0e1d4fd0ddc45460b9509b8d82d5410f5f27962cd720b"
SOURCE = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "rtm-dory2-epoch-f41c8a0dd"
    / "epoch.json"
)
ARMS = ["late", "earlyWithFutureKeys", "eitherWithFutureKeys", "direct"]
META = {
    "registration": REG,
    "epoch": EPOCH,
    "synthetic": True,
    "arms": ARMS,
    "pred": "arm, desired row, absolute A/B signs",
    "positions": "0 unchanged, 1 late, 2 early. arm by row, omitting direct",
    "edits": "actual first-column vector, arm by row, omitting direct",
    "stages": "clean, corrupt, repair, withdraw. Event decision relative to old A selects the desired row.",
}


def load_inputs():
    data = io.load(SOURCE, EPOCH)
    ep.audit(data)
    return data


def description(rows):
    inputs, _ = ep.project(rows)
    q, k, v, g, beta = inputs
    state = ep.final_state(k, v, g, beta)
    axes = q[:, 7:, 0]
    transport = torch.eye(2, dtype=q.dtype).expand(len(rows), 2, 2)
    for t in range(4, 8):
        key = unit(k[:, t, 0, 0])[..., None]
        transition = torch.eye(2, dtype=q.dtype) - beta[:, t, 0, :, None] * (
            key @ key.mT
        )
        transport = g[:, t, :, None].exp() * (transition @ transport)
    cap = 0.05 * torch.minimum(
        g[:, 4:, 0].sum(1).exp(), torch.linalg.matrix_norm(state)
    )
    return {
        "rows": rows,
        "state": state.numpy(),
        "axes": axes.numpy(),
        "transport": transport.numpy(),
        "cap": cap.numpy(),
    }


def project_pair(normal, rhs):
    """Point of smallest norm in two half planes given independent normals."""
    line = normal * (rhs / (normal**2).sum(2))[:, :, None]
    intersection = np.linalg.solve(normal, rhs[..., None]).squeeze(-1)
    choices = np.concatenate(
        [np.zeros_like(line[:, :1]), line, intersection[:, None]], 1
    )
    slack = normal @ choices.transpose(0, 2, 1) - rhs[:, :, None]
    valid = (slack >= -1e-14).all(1)
    if not valid.any(1).all():
        raise ValueError("No valid projection")
    cost = np.where(valid, (choices**2).sum(2), np.inf)
    return choices[np.arange(len(normal)), cost.argmin(1)]


def problem(raw, early):
    goal = raw["rows"][:, [3, 1]]
    signed = raw["axes"] * goal[..., None]
    rhs = -(signed @ raw["state"][:, :, :1])[:, :, 0]
    normal = signed @ raw["transport"] if early else signed
    cap = np.full_like(raw["cap"], 0.05) if early else raw["cap"]
    return normal, rhs, cap


def construct(raw, early):
    normal, rhs, cap = problem(raw, early)
    bound = np.linalg.norm(project_pair(normal, rhs), axis=1)
    possible = bound <= cap
    # Interior witnesses certify positive signs unambiguously. Fractions
    # independently check both their sizes and all negative certificates.
    z = project_pair(normal, rhs + 1e-9)
    if (np.linalg.norm(z[possible], axis=1) > cap[possible]).any():
        raise ValueError("Unresolved boundary on the cap")
    return possible, np.where(possible[:, None], z, 0.0)


def edits(raw):
    paired = np.arange(len(raw["rows"])).reshape(-1, 2, 216)[:, ::-1].reshape(-1)
    np.testing.assert_array_equal(raw["rows"][paired, 3], -raw["rows"][:, 3])
    late = raw["reachable"]
    early = raw["early"]
    code = np.stack((late.astype(int), 2 * early, np.where(late, 1, 2 * early)))
    same = np.arange(len(paired))
    index = np.where(code != 0, same, paired)
    method = np.where(code != 0, code, code[:, paired])
    vec = np.where(
        (method == 1)[..., None], raw["witness"][index], raw["earlyWitness"][index]
    )
    return method, np.where((method != 0)[..., None], vec, 0.0)


def predict(raw, positions, z):
    propagated = (raw["transport"] @ z[..., None])[..., 0]
    final = raw["state"][None, :, :, 0] + np.where(
        (positions == 2)[..., None], propagated, z
    )
    signs = np.where((raw["axes"] @ final[..., None])[..., 0] > 0, 1, -1)
    direct = raw["rows"][:, [3, 1]]
    return np.concatenate([signs, direct[None]])


def freeze(epoch):
    data = description(epoch["rows"])
    data["reachable"], data["witness"] = construct(data, False)
    data["early"], data["earlyWitness"] = construct(data, True)
    positions, z = edits(data)
    scores = predict(data, positions, z)
    stages = np.stack(
        [epoch[k][3] for k in ("decision", "corrupted", "repaired", "rollback")]
    )
    return dict(**data, pred=scores, positions=positions, edits=z, stages=stages)


def audit(data, epoch):
    from rtm_repair_memodaydory_conecheck import verify

    proof = verify(data)
    if not proof["reproduced"]:
        raise ArithmeticError("Could not verify the sign constraints")
    canonical = freeze(epoch)
    if set(data) != set(canonical):
        raise ValueError("Unexpected capture schema")
    for name in canonical:
        np.testing.assert_array_equal(data[name], canonical[name], strict=True)
    np.testing.assert_array_equal(data["stages"][:2], data["stages"][2:])
    for arm, method in enumerate(data["positions"]):
        z = data["edits"][arm]
        # Independently replay the chosen early or late edit using each
        # saved response map; direct predicted signs are already explicit.
        state = data["state"][:, :, 0].copy()
        np.testing.assert_array_equal(z[method == 0], 0.0)
        state[method == 1] += z[method == 1]
        ix = method == 2
        state[ix] += np.einsum("ijk,ik->ij", data["transport"][ix], z[ix])
        read = np.einsum("ijk,ik->ij", data["axes"], state)
        np.testing.assert_array_equal(data["pred"][arm], np.where(read > 0, 1, -1))
    return proof


def run(command, folder, digest=None):
    path = folder / "cone.json"
    epoch = load_inputs()
    if command == "freeze":
        io.save(path, META, freeze(epoch))
        return
    if command != "verify" or not digest:
        raise ValueError("Missing signed input digest")
    data = io.load(path, digest)
    if json.loads(path.read_text()) != {
        **META,
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Wrong cone registration")
    checks = audit(data, epoch)
    from rtm_repair_memodaydory_conegrade import grade

    return {"seal": digest, "audit": checks, "result": grade(data, epoch)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["freeze", "verify"])
    p.add_argument("folder", type=Path)
    p.add_argument("digest", nargs="?")
    args = p.parse_args()
    out = run(args.command, args.folder, args.digest)
    if out is not None:
        print(json.dumps(out, sort_keys=True, allow_nan=False))
