export function summarize(model, rows) {
  let known = 0, votes = 0;
  for (const row of rows) {
    if (row.y === null) continue;
    known++;
    votes += model.vote(row);
  }
  return {known, votes};
}

export function fitSupportCount(model, training) {
  const counts = Array.from({length: model.supportSize + 1},
    (_, known) => Array.from({length: known + 1}, () => ({n: 0, yes: 0})));
  // Each subset contributes once per environment. No extra labels or calls are acquired.
  for (const {rows, query, outcome} of training) {
    const target = model.vote({x: query, y: outcome});
    for (let mask = 0; mask < 1 << rows.length; mask++) {
      const {known, votes} = summarize(model, rows.filter((_, i) => mask >> i & 1));
      counts[known][votes].n++;
      counts[known][votes].yes += target;
    }
  }
  return {
    vote: model.vote,
    supportSize: model.supportSize,
    predictCounts(query, {known, votes}) {
      const {n, yes} = counts[known][votes];
      const p = (yes + 1) / (n + 2);
      return model.vote({x: query, y: 0}) ? 1 - p : p;
    },
  };
}
