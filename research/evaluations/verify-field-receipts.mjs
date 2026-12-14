/** Verify two independently authorized receipts over the exact field approval bytes. */
import {readFileSync} from "node:fs";
import {createPublicKey} from "node:crypto";
import {boundScopeValue} from "../autoresearch/scope-receipt.mjs";

const proof = JSON.parse(readFileSync(0, "utf8"));
const bytes = Buffer.from(proof.data, "base64");
const owner = createPublicKey(proof.ownerKey);
const reviewer = createPublicKey(proof.reviewerKey);
if (![1, 2].includes(proof.version) || owner.asymmetricKeyType !== "ed25519" ||
    reviewer.asymmetricKeyType !== "ed25519" || owner.equals(reviewer)) {
  process.exitCode = 1;
} else {
  const expected = role => ({id: proof.capture, contract: `rtm/field-approval/${role}/${proof.version}`, bytes});
  const authorized = boundScopeValue(expected("data-owner"), proof.ownerReceipt, owner) === true;
  const evaluated = boundScopeValue(expected("reviewer"), proof.reviewerReceipt, reviewer) === true;
  process.exitCode = authorized && evaluated ? 0 : 1;
}
