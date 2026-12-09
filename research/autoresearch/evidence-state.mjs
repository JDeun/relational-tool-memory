import assert from "node:assert/strict";
import {summarize} from "./support-count.mjs";

export function evidenceState(model, rows) {
  assert.equal(rows.length, model.supportSize, "scope of fitted support");
  const state = votes => {
    assert(Number.isInteger(votes) && votes >= 0 && votes <= model.supportSize, "invalid vote aggregate");
    return Object.freeze({
      votes,
      predict: query => model.predictVotes(query, votes),
      // The caller supplies old and replacement rows from the authenticated revision ledger.
      correct(before, after) {
        assert.equal(before.x, after.x, "changed descriptor requires a new view");
        return state(votes - model.vote(before) + model.vote(after));
      },
    });
  };
  return state(rows.reduce((n, row) => n + model.vote(row), 0));
}

export function partialEvidenceState(model, rows) {
  const state = (size, known, votes) => {
    assert(0 <= votes && votes <= known && known <= size && size <= model.supportSize,
      "partial support count invariant");
    return Object.freeze({
      size, known, votes,
      predict: query => model.predictCounts(query, {known, votes}),
      // Both rows must come from adjacent authenticated views of this support scope.
      replace(before, after) {
        assert(before !== null || after !== null, "missing evidence change");
        if (before !== null && after !== null) {
          assert.equal(before.id, after.id, "changed contributor");
          assert.equal(before.x, after.x, "changed descriptor requires a new view");
        }
        const oldRows = before === null ? [] : [before];
        const newRows = after === null ? [] : [after];
        const oldPart = summarize(model, oldRows), newPart = summarize(model, newRows);
        return state(size - oldRows.length + newRows.length,
          known - oldPart.known + newPart.known, votes - oldPart.votes + newPart.votes);
      },
    });
  };
  const {known, votes} = summarize(model, rows);
  return state(rows.length, known, votes);
}
