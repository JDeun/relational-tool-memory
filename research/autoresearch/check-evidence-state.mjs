import assert from "node:assert/strict";
import {evidenceState} from "./evidence-state.mjs";
import {fit} from "./model.mjs";

const bit = (x, i) => x >> i & 1;
const totals = [];
for (const size of [4, 16]) {
  let checks = 0;
  for (const interaction of [0, 1]) {
    const coords = Array.from({length: size}, (_, i) => [0, 1, 2, 4][i % 4]);
    const relation = x => bit(x, 0) ^ bit(x, 2) ^ (interaction & bit(x, 0) & bit(x, 1));
    const training = Array.from({length: 14}, (_, i) => {
      const mode = i % 2, query = Math.floor(i / 2);
      return {query, outcome: relation(query) ^ mode, rows: coords.map(x => ({x, y: relation(x) ^ mode}))};
    });
    const model = fit(training, 64);
    assert.equal(model.selected, interaction ? 13 : 5);
    let calls = 0;
    const metered = {...model, vote(row) { calls++; return model.vote(row); }};
    for (let mask = 0; mask < 16; mask++) {
      const rows = coords.map((x, i) => ({x, y: bit(mask, i % 4)}));
      const original = evidenceState(metered, rows);
      const initialVotes = original.votes;
      for (const [i, before] of rows.entries()) {
        const after = {...before, y: 1 - before.y};
        const full = rows.map((row, j) => i === j ? after : row);
        calls = 0;
        const revised = original.correct(before, after);
        assert.equal(calls, 2);
        assert.equal(revised.correct(after, before).votes, initialVotes);
        for (let query = 0; query < 8; query++) {
          assert.equal(revised.predict(query), model.predict(query, full));
          assert.equal(original.predict(query), model.predict(query, rows));
          checks++;
        }
      }
      assert.throws(() => original.correct(rows[0], {...rows[0], x: 7}), /changed descriptor/);
      assert.throws(() => original.correct(rows[0], {...rows[0], y: null}), /complete binary/);
    }
  }
  totals.push({supportRows: size, cases: checks, denseTransformsPerCorrection: size, incrementalTransformsPerCorrection: 2});
}
console.log(JSON.stringify({comparisons: totals.reduce((t, row) => t + row.cases, 0), totals}, null, 2));
