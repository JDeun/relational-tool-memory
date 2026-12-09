import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {readFileSync} from "node:fs";
import {createInterface} from "node:readline";

export async function pilotViews(input, {full = false, allCalls = false} = {}) {
  const fixture = JSON.parse(readFileSync(new URL("../results/rtm-autoresearch-088.json", import.meta.url), "utf8"));
  const training = [], support = [], heldout = {seen: [], search: []}, scale = [], searchGroups = [];
  const counts = allCalls ? Object.fromEntries(["train", "search"].map(split =>
    [split, Array.from({length: 512}, () => Array(6).fill(0))])) : null;
  const hash = createHash("sha256");
  for await (const line of createInterface({input, crlfDelay: Infinity})) {
    hash.update(line).update("\n");
    const {manifest, observations} = JSON.parse(line);
    const index = Number(manifest.id.split("-").at(-1));
    const row = {...observations[0], g: manifest.reset};
    if (counts && (manifest.split === "search" || manifest.split === "train" && index >= 8)) {
      assert.equal(observations.length, 16);
      for (const {x, y} of observations) {
        const state = x.reduce((n, value) => 2 * n + value - 2, 0);
        counts[manifest.split][state][y ?? 5]++;
      }
    }
    if (manifest.split === "train") {
      if (index < 8) {
        const capture = `support-${index}`;
        support.push({...row, capture, revision: `${capture}-1`, cluster: row.g, rho: 1, importance: 1});
      } else {
        if (index < 40) training.push(row);
        else if (index < 168) heldout.seen.push(row);
        if (full) scale.push(row);
      }
    } else if (manifest.split === "search") {
      searchGroups.push(manifest.reset);
      if (index < 128) heldout.search.push(row);
    }
  }
  const fixtureDigest = hash.digest("hex");
  assert.equal(fixtureDigest, fixture.fixture_sha256);
  assert.deepEqual([support.length, training.length, heldout.seen.length, heldout.search.length], [8, 32, 128, 128]);
  assert.equal(new Set([...support, ...training, ...heldout.seen, ...heldout.search].map(row => row.g)).size, 296);
  if (full) assert.equal(new Set([...scale, ...support].map(row => row.g)).size, 4096);
  const observed = support.filter(row => row.y !== null);
  const prior = Array.from({length: 5}, (_, y) => 0.01 + 0.95 * (1 + observed.filter(row => row.y === y).length) / (5 + observed.length));
  return {fixtureDigest, support, observed, training, heldout, scale, prior, counts, searchGroups};
}
