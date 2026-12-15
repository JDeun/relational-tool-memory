# Request-bound shadow execution receipts

## Hypothesis and gates

A shadow forecast must receive an outcome from the provider execution of that exact request. The prior external-reference mode requires the policy version and a dispatch grant. Use a same-policy execution of a different payload with a different outcome as the negative control. Run both OpenAPI and MCP through the schema service and a durable provider.

- R444 measures whether the old capture scores the mislabeled result. Keep the control result.
- R445 requires correct receipts to label an eligible attempt exactly once, including after loss of the first response and provider and service restart. Reject missing receipts, mismatched payloads, context, scope, attempts, policy versions or outcomes. Mismatches cannot label the cohort or change a recorded result. Keep pending and policy-changed rows in the cohort and out of utility scoring.
- Keep the strict capture comparison bound to the independent roster and signed review. Its export contains pseudonyms and the verification result. Raw inputs, provider receipts and raw request digests must stay out of the export and capture database.
- Count approved customer cases separately. An operator must register and trust the provider behind the receipt and control which credential can submit it. The receipt verifies matching content within that boundary.
