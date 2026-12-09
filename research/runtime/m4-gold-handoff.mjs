import assert from "node:assert/strict";
import {createHash, randomBytes} from "node:crypto";
import {existsSync, mkdirSync, readFileSync, readdirSync} from "node:fs";
import {join} from "node:path";
import {pathToFileURL} from "node:url";
import {calls, captureCategories, plannedGroup, size} from "../reference/freeze-environment-v1.mjs";
import {evaluateGoldHoldout, goldCommitment} from "../reference/freeze-gold-evaluation-v1.1.mjs";
import {installRecord} from "../reference/immutable-record.mjs";
import {STATUS} from "../reference/outcome-transfer-v0.1.mjs";

const sha = bytes => createHash("sha256").update(bytes).digest("hex");
const readJSON = path => JSON.parse(readFileSync(path, "utf8"));
const categories = Object.keys(STATUS);

function prepare(directory, publicPath, seedFor) {
  assert(!existsSync(publicPath), "public holdout file already exists");
  mkdirSync(directory, {mode: 0o700});
  const seeds = [], labels = [];
  const groups = Array.from({length: size.final}, (_, index) => {
    const seed = seedFor(index);
    seeds.push(seed);
    const group = plannedGroup("final", index, seed);
    const id = group.manifest.reset;
    const queries = Array.from({length: calls}, (_, call) => {
      const queryId = `${group.manifest.id}/${call}`;
      const y = categories.indexOf(group.evaluate(call).truth);
      assert(y >= 0);
      labels.push({id: queryId, y});
      return {id: queryId, x: captureCategories(group.capture(call))};
    });
    return {id, queries};
  });
  assert.equal(new Set(seeds).size, size.final, "independent reset identities");
  const salt = seedFor("salt");
  const commitment = goldCommitment(salt, labels);
  const bytes = JSON.stringify({schema: "rtm/m4-public-holdout/1", groups, commitment});
  const publicDigest = sha(bytes);
  installRecord(join(directory, "gold.json"), JSON.stringify({seeds, salt, labels}));
  installRecord(join(directory, "identity.json"), JSON.stringify({publicDigest, commitment}));
  installRecord(publicPath, bytes);
  return {publicDigest, commitment};
}

function score(directory, publicPath, submissionPath) {
  const {publicDigest, commitment} = readJSON(join(directory, "identity.json"));
  const bytes = readFileSync(publicPath, "utf8");
  assert.equal(sha(bytes), publicDigest, "public holdout digest mismatch");
  const published = JSON.parse(bytes);
  assert(published.schema === "rtm/m4-public-holdout/1" && published.commitment === commitment);
  const submission = readFileSync(submissionPath, "utf8");
  const {publicDigest: submitted, plan, support} = JSON.parse(submission);
  assert.equal(submitted, publicDigest, "forecast submission holdout mismatch");
  assert.equal(plan.holdoutGroups.length, size.final, "incomplete final groups");
  for (const [i, {id, queries}] of published.groups.entries()) {
    const candidate = plan.holdoutGroups[i];
    assert(candidate.id === id && candidate.queries.length === calls
      && queries.every((query, j) => query.id === candidate.queries[j].id), "incomplete or reordered final queries");
  }
  // The trusted evaluator directory owns the receipt. Reject any earlier attempt before resealing the plan.
  assert(!readdirSync(directory).some(file => file.endsWith(".opened.json")), "holdout already opened");
  return evaluateGoldHoldout(directory, publicDigest, plan, support, commitment,
    () => readJSON(join(directory, "gold.json")), sha(submission));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [command, directory, publicPath, submissionPath, ...extra] = process.argv.slice(2);
  if (command === "prepare" && directory && publicPath && !submissionPath) {
    console.log(JSON.stringify(prepare(directory, publicPath, () => randomBytes(32).toString("hex"))));
  } else if (command === "score" && directory && publicPath && submissionPath && !extra.length) {
    console.log(JSON.stringify(score(directory, publicPath, submissionPath)));
  } else {
    throw new Error("usage: m4-gold-handoff.mjs prepare PRIVATE_DIR PUBLIC_MANIFEST | score PRIVATE_DIR PUBLIC_MANIFEST SUBMISSION");
  }
}

export {prepare, score, sha};
