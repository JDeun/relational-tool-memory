# Paired utility after receipt-bound learning and correction

## R448 preregistration

R445 validated label integrity in the strict capture and R441 validated receipt-bound observations in the learning journal. This trial connects both through the same deployment. Reuse the two regional providers and held requests from R436. Learn with actual outcomes plus version-bound instrument reads and probes. Contradict a confirmed probe with a journal correction, independently re-execute it, restore its outcome and verify that held probabilities exactly match the pre-correction snapshot. Score 12 previously unexecuted requests per provider in the receipt-bound capture, one time per request. Require all 24 outcomes to be correctly forecast and labeled with valid receipts and the signed enrollment to reconcile.

Compare against all supported threshold relations fitted to the same observations from `quota_comparisons`. Use the default field policy's Brier gain of 0.025 and maximum per-scope regression of 0.02. Require full paired coverage for these 24 cases. Record both predictive scores regardless of whether the fixed test meets the utility gates. The precedent for this comparator is R436; the learned memory and capture are the same service in R448. Model utility estimates apply to controlled fixtures and the customer case count stays zero.

The first execution at `fe9ee5e6f202b30004d570fee39c433a8bd9dab2` stopped at the shared fixture's cross-scope check. Strict capture returns a receipt conflict before looking up another scope's event. The older fixture expected an unknown attempt. Update the fixture to require the strict error and rerun the original samples and thresholds.

## R448 result and decision

Both providers exposed the previously unobserved `capacity` condition. OpenAPI used nine actual probes and MCP used six. The independent recheck restored all 24 held probabilities exactly. Each prediction classified the tool outcome correctly and all 24 labels passed strict receipt admission and signed cohort reconciliation. The same-evidence comparator had one supported rule per provider and was also correct on all 24. Its Brier loss was 0, while RTM's loss was 0.00548059. The paired gain of −0.00548059 missed the 0.025 target, and the short run missed the field policy's minimum time window. Keep the verified learning and correction path and retain the failed utility result. Within this fixture, a nonnegative loss cannot improve on a zero-loss comparison. [R448 result](../research/results/rtm-autoresearch-448.json)

Run with the Mac fixture dependencies, the offline model and commit recorded in the result.

```sh
PYTHONPATH="$PWD:$PWD/tests:$PWD/research/runtime" \
  python research/evaluations/rtm_schema_receipt_utility.py \
  --checkpoint "$checkpoint" \
  --weights research/models/rtm-persistent-sparse.safetensors \
  --release-commit "$(git rev-parse HEAD)"
```
