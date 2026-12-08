// M3 fixed-family evaluation contract; fixture groups are not target data.
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {pathToFileURL} from "node:url";
import {canonical} from "./evidence-contract-v0.2.mjs";

const floor = .0001;
const logRange = Math.log(1 / floor);
const sortById = (a, b) => a.id < b.id ? -1 : Number(a.id > b.id);

function fields(row, required) {
  assert(row && typeof row === "object" && !Array.isArray(row)
    && Object.keys(row).length === required.length && required.every(key => Object.hasOwn(row, key)),
  "evaluation schema");
}

function distinct(seen, id) {
  assert(typeof id === "string" && id.length > 0 && id.trim() === id && id !== "unknown" && !seen.has(id),
    "duplicate or invalid evaluation identity");
  seen.add(id);
  return id;
}

function distribution(p) {
  assert(Array.isArray(p) && p.length === 5 && p.every(x => Number.isFinite(x) && x >= floor && x <= 1)
    && Math.abs(p.reduce((sum, x) => sum + x, 0) - 1) <= 1e-12, "probability distribution");
  return p.slice();
}

function sealEvaluation({searchGroups, holdoutGroups, candidates, alpha, minGain}) {
  assert(Number.isFinite(alpha) && alpha > 0 && alpha < 1
    && Number.isFinite(minGain) && minGain >= 0 && minGain < logRange, "evaluation budget");
  assert(Array.isArray(searchGroups) && Array.isArray(holdoutGroups) && holdoutGroups.length > 0
    && Array.isArray(candidates) && candidates.length > 0, "nonempty holdout and candidate family");
  const groupIds = new Set(), queryIds = new Set(), candidateIds = new Set();
  const search = searchGroups.map(group => distinct(groupIds, group)).sort();
  const holdout = holdoutGroups.map(group => {
    fields(group, ["id", "queries"]);
    const id = distinct(groupIds, group.id);
    assert(Array.isArray(group.queries) && group.queries.length > 0, "nonempty holdout group");
    const queries = group.queries.map(query => {
      fields(query, ["id", "baseline"]);
      return {id: distinct(queryIds, query.id), baseline: distribution(query.baseline)};
    }).sort(sortById);
    return {id, queries};
  }).sort(sortById);
  const family = candidates.map(candidate => {
    fields(candidate, ["id", "forecasts"]);
    const id = distinct(candidateIds, candidate.id);
    assert(Array.isArray(candidate.forecasts) && candidate.forecasts.length === queryIds.size, "forecast coverage");
    const seen = new Set();
    const forecasts = candidate.forecasts.map(forecast => {
      fields(forecast, ["id", "p"]);
      assert(queryIds.has(forecast.id), "unknown forecast query");
      return {id: distinct(seen, forecast.id), p: distribution(forecast.p)};
    }).sort(sortById);
    return {id, forecasts};
  }).sort(sortById);
  const binding = createHash("sha256")
    .update(canonical({schema: "rtm/fixed-holdout/1", search, holdout, family, alpha, minGain, floor}))
    .digest("hex");
  const radius = 2 * logRange * Math.sqrt((Math.log(family.length) - Math.log(alpha)) / (2 * holdout.length));
  let consumed = false;
  return {
    binding,
    evaluate(revealed) {
      assert(!consumed, "holdout already opened");
      // A malformed revelation still consumes this one-use evaluation.
      consumed = true;
      assert(Array.isArray(revealed) && revealed.length === queryIds.size, "holdout label coverage");
      const labels = new Map();
      for (const label of revealed) {
        fields(label, ["id", "y"]);
        assert(queryIds.has(label.id) && !labels.has(label.id), "unknown or duplicate holdout label");
        assert(label.y === null || Number.isInteger(label.y) && label.y >= 0 && label.y < 5, "holdout label");
        labels.set(label.id, label.y);
      }
      const observed = [...labels.values()].filter(y => y !== null).length;
      const results = family.map(candidate => {
        const forecasts = new Map(candidate.forecasts.map(({id, p}) => [id, p]));
        let sum = 0;
        for (const {queries} of holdout) {
          let groupSum = 0;
          for (const {id, baseline} of queries) {
            const p = forecasts.get(id), y = labels.get(id);
            const differences = baseline.map((prior, index) => Math.log(p[index] / prior));
            groupSum += y === null ? Math.min(...differences) : differences[y];
          }
          sum += groupSum / queries.length;
        }
        const empiricalFloor = sum / holdout.length;
        const lower = Math.max(-logRange, empiricalFloor - radius);
        return {id: candidate.id, empiricalFloor, lower, accepted: observed > 0 && lower > minGain};
      });
      const selected = results.filter(row => row.accepted)
        .sort((a, b) => b.lower - a.lower || sortById(a, b))[0]?.id ?? null;
      return {binding, groups: holdout.length, observed, candidates: family.length, radius, results, selected};
    },
  };
}

const baseline = [.2, .2, .2, .2, .2];
const gains = [.8, .05, .05, .05, .05];

function plan(count, includeControl = true) {
  const holdoutGroups = Array.from({length: count}, (_, index) => ({
    id: `g-${index}`, queries: [{id: `q-${index}`, baseline: baseline.slice()}],
  }));
  const forecasts = p => holdoutGroups.map(({queries: [{id}]}) => ({id, p: p.slice()}));
  const candidates = [{id: "improve", forecasts: forecasts(gains)}];
  if (includeControl) candidates.push({id: "control", forecasts: forecasts(baseline)});
  return {searchGroups: ["search"], holdoutGroups, candidates, alpha: .05, minGain: .01};
}

const labels = input => input.holdoutGroups.flatMap(group => group.queries.map(query => ({id: query.id, y: 0})));

function run() {
  const tests = [], metrics = {};
  function test(name, body) { body(); tests.push(name); }
  test("one sealed family selects only a positive simultaneous lower bound", () => {
    const input = plan(960);
    const result = sealEvaluation(input).evaluate(labels(input));
    const singleton = plan(960, false);
    const comparison = sealEvaluation(singleton).evaluate(labels(singleton));
    assert.equal(result.selected, "improve");
    assert(result.radius > comparison.radius);
    assert(result.results.find(row => row.id === "control").lower < 0);
    metrics.twoCandidateRadius = result.radius;
    metrics.singletonRadius = comparison.radius;
    metrics.improvementLower = result.results.find(row => row.id === "improve").lower;
  });
  test("holdout group identities cannot overlap with search or with each other", () => {
    const input = plan(2);
    input.searchGroups.push("g-0");
    assert.throws(() => sealEvaluation(input), /evaluation identity/);
    const duplicate = plan(2);
    duplicate.holdoutGroups[1].id = duplicate.holdoutGroups[0].id;
    assert.throws(() => sealEvaluation(duplicate), /evaluation identity/);
  });
  test("a query-rich group has the same weight as a single-query group", () => {
    const input = plan(2, false);
    for (let n = 0; n < 8; n++) {
      input.holdoutGroups[0].queries.push({id: `extra-${n}`, baseline});
      input.candidates[0].forecasts.push({id: `extra-${n}`, p: gains});
    }
    const evaluate = labels(input).map(label => ({...label, y: label.id === "q-1" ? 1 : 0}));
    assert.equal(sealEvaluation(input).evaluate(evaluate).results[0].empiricalFloor, 0);
  });
  test("all completions dominate the lower empirical gain with missing labels", () => {
    const input = plan(2, false);
    const missing = labels(input).map(label => ({...label, y: null}));
    const bound = sealEvaluation(input).evaluate(missing);
    assert.equal(bound.selected, null);
    const completions = [];
    for (let a = 0; a < 5; a++) for (let b = 0; b < 5; b++) {
      const full = [{id: "q-0", y: a}, {id: "q-1", y: b}];
      completions.push(sealEvaluation(input).evaluate(full).results[0].empiricalFloor);
    }
    assert.equal(bound.results[0].empiricalFloor, Math.min(...completions));
  });
  test("later changes to the input cannot alter the sealed forecasts", () => {
    const input = plan(2, false);
    const sealed = sealEvaluation(input);
    input.candidates[0].forecasts[0].p = baseline;
    const result = sealed.evaluate(labels(input));
    assert.equal(result.results[0].empiricalFloor, Math.log(4));
    assert.notEqual(sealed.binding, sealEvaluation(input).binding);
    assert.throws(() => sealed.evaluate(labels(input)), /already opened/);
  });
  test("invalid queries, candidates or labels cannot change the evaluation family", () => {
    const input = plan(2);
    const repeated = {...input, candidates: [input.candidates[0], input.candidates[0]]};
    assert.throws(() => sealEvaluation(repeated), /evaluation identity/);
    const queryRepeated = plan(2);
    queryRepeated.holdoutGroups[1].queries[0].id = "q-0";
    assert.throws(() => sealEvaluation(queryRepeated), /evaluation identity/);
    const unknown = [{id: "q-0", y: 0}, {id: "new", y: 1}];
    const opened = sealEvaluation(input);
    assert.throws(() => opened.evaluate(unknown), /holdout label/);
    assert.throws(() => opened.evaluate(labels(input)), /already opened/);
    const repeatedLabel = [{id: "q-0", y: 0}, {id: "q-0", y: 1}];
    assert.throws(() => sealEvaluation(input).evaluate(repeatedLabel), /holdout label/);
    assert.throws(() => sealEvaluation(input).evaluate([{id: "q-0", y: 1}]), /label coverage/);
  });
  test("label memorization can create positive empirical gain while lowering population gain", () => {
    const uniform = [.49, .49, .01, .005, .005];
    const memorized = [.96, .02, .01, .005, .005];
    const hit = Math.log(memorized[0] / uniform[0]);
    const miss = Math.log(memorized[1] / uniform[1]);
    metrics.empiricalAfterLabelLeak = hit;
    metrics.independentLabelGain = (hit + miss) / 2;
    assert(hit > 0 && metrics.independentLabelGain < 0);
  });
  return {passed: tests.length, tests, metrics};
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  console.log(JSON.stringify(run(), null, 2));
}

export {sealEvaluation};
