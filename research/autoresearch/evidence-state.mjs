import assert from "node:assert/strict";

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
