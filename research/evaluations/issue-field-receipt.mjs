/** Issue a detached field receipt on a reviewer's own trusted machine. */
import {createPrivateKey} from "node:crypto";
import {readFileSync} from "node:fs";
import {issueScopeReceipt, scopePayloadHash} from "../autoresearch/scope-receipt.mjs";

const [role, capturePath, policyPath, approvalPath, keyPath, cohortPath, ...extra] = process.argv.slice(2);
if (!["data-owner", "reviewer"].includes(role) || !keyPath || extra.length) {
  console.error("Usage: node issue-field-receipt.mjs ROLE CAPTURE POLICY APPROVAL PRIVATE_KEY [COHORT]");
  process.exitCode = 2;
} else {
  try {
    const captureBytes = readFileSync(capturePath);
    const policyBytes = readFileSync(policyPath);
    const bytes = readFileSync(approvalPath);
    const capture = JSON.parse(captureBytes);
    const approval = JSON.parse(bytes);
    const key = createPrivateKey(readFileSync(keyPath));
    const version = cohortPath ? 2 : 1;
    const validCohort = cohortPath ? approval.cohort_sha256 === scopePayloadHash(readFileSync(cohortPath)) :
      !Object.hasOwn(approval, "cohort_sha256");
    if (!/^[0-9a-f]{64}$/.test(capture.capture) || approval.schema !== `rtm/field-approval/${version}` || !validCohort ||
        approval.capture_sha256 !== scopePayloadHash(captureBytes) ||
        approval.policy_sha256 !== scopePayloadHash(policyBytes) || key.asymmetricKeyType !== "ed25519") {
      throw new Error("Invalid receipt inputs.");
    }
    const receipt = issueScopeReceipt({id:capture.capture, contract:`rtm/field-approval/${role}/${version}`, bytes}, true, key);
    console.log(JSON.stringify(receipt));
  } catch {
    console.error("Could not issue a field receipt for the supplied capture, policy, approval and key.");
    process.exitCode = 1;
  }
}
