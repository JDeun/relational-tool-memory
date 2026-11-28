# Parallel mathematical pilot 009 — predictive lifecycle guard (partial)

M3 only. Preserve A, B-static and B-dynamic. Geometry proposes a change; a separate predictive guard compares two valid partitions of the same weighted rows with frozen parameters. For fixed probes, define gain = weighted labeled NLL(old) − NLL(new) + λ(number of old slots − number of new slots). Require positive minimum gain and maximum probe TV and forward KL within fixed tolerances. Missing labels cannot justify a change by complexity alone. All probes, including missing labels, enter retention checks. For bounded utility in [0,1], absolute expected utility change is bounded by TV; Pinsker gives TV² ≤ KL/2. These are pointwise statements, not population guarantees. The fixture checks all 32 binary utility vertices.

The thresholds λ=.001, TV=1e-5, KL=1e-5 are constructed choices, not calibrated values. The same-center merge from pilot 008 is rejected under strict tolerance but accepted under loose tolerance. Finite probe agreement cannot guarantee unseen-input equivalence. The guard does not identify causal relations or prove semantic equivalence. Probe provenance, disjoint chronological support/target admission, missing-label bounds, selection multiplicity, integration into projected lifecycle replay, birth/retire semantics and matched A/B costs remain open. No training or M4. The scorer is a mathematical witness, not a production acceptance API.

Results: {
  "strict": {
    "gain": 0.0011084181543233864,
    "worstTV": 0.00005398096213617143,
    "worstKL": 6.199833812576248e-9,
    "knownWeight": 1,
    "accepted": false
  },
  "loose": {
    "gain": 0.0011084181543233864,
    "worstTV": 0.00005398096213617143,
    "worstKL": 6.199833812576248e-9,
    "knownWeight": 1,
    "accepted": true
  },
  "utility": {
    "tv": 0.00005398096213617143,
    "kl": 6.199833812576248e-9,
    "vertices": 32
  }
}
