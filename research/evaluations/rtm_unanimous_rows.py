from learned_relation_proposals import consistent_hypotheses
from rtm_evidence_quorum import independent_majority


def recover_with_unanimity(baseline, observations):
    if baseline and not consistent_hypotheses(baseline):
        return independent_majority(observations, minimum_agreement=5)
    return baseline
