"""Compare isolated capability writes during partial-source policy transfer."""

import json
from itertools import product

import torch
from rtm_function_worlds import descriptor
from rtm_joint_policy_transfer import JointEvents, JointPairs
from rtm_partial_source_transfer import arguments, run

from rtm_model.memory import CAPABILITIES, SLOTS, Observation

PARTIAL_COMMIT = "a063cc6582d46b9e8193585daefe3be16e67c791"
SLOTS_PER_CAPABILITY = SLOTS // CAPABILITIES


class CapabilityWrites:
    def address_weights(self, addresses, descriptors):
        allowed = descriptors[..., :CAPABILITIES].bool().repeat_interleave(SLOTS_PER_CAPABILITY, dim=-1)
        return addresses.masked_fill(~allowed, -torch.inf).softmax(dim=-1)


class CapabilityPairs(CapabilityWrites, JointPairs):
    pass


class CapabilityEvents(CapabilityWrites, JointEvents):
    pass


def verify_write_isolation():
    torch.manual_seed(475)
    tested = 0
    max_delta = 0.
    for architecture, kind, other in product((CapabilityPairs, CapabilityEvents), range(CAPABILITIES), range(CAPABILITIES)):
        if kind == other:
            continue
        memory = architecture(relational=True).eval().requires_grad_(False)

        def records(capability):
            return [Observation(f"tool-{capability}-{a}", f"witness-{capability}-{a}", descriptor(capability, a, 0, 1), a)
                    for a in (0, 1)]

        memory.replace_observations(records(kind))
        start = kind * SLOTS_PER_CAPABILITY
        end = start + SLOTS_PER_CAPABILITY
        before = memory._state_relations.clone()
        assert torch.count_nonzero(before[:, :start]) == torch.count_nonzero(before[:, end:]) == 0
        assert torch.count_nonzero(before[:, start:end]) > 0
        memory.replace_observations((*records(kind), *records(other)))
        delta = float((memory._state_relations[:, start:end] - before[:, start:end]).abs().max())
        assert delta <= 8 * torch.finfo(before.dtype).eps
        max_delta = max(delta, max_delta)
        tested += 1
    return {"cases": tested, "maximumOtherSourceWriteDelta": max_delta}


if __name__ == "__main__":
    args = arguments()
    report = run(args, run_id=475, architecture=(CapabilityPairs, CapabilityEvents), frozen_commit=PARTIAL_COMMIT,
                 frozen_threshold=.01, split="capability-physical")
    if args.use_trained:
        report["independentWriteIsolation"] = verify_write_isolation()
    print(json.dumps(report, indent=2, sort_keys=True))
