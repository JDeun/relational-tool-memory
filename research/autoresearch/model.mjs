// Coefficients are ordered by the public terms they compose.
const terms = [1, 2, 4, 3, 5, 6];

function effect(x, weights) {
  return terms.reduce((y, term, i) => (weights >> i & 1) && (x & term) === term ? y ^ 1 : y, 0);
}

export function fit(training, limit) {
  const voteCount = (rows, weights) => rows.reduce((n, {x, y}) => n + (y ^ effect(x, weights)), 0);
  const candidates = 1 << terms.length;
  if (candidates > limit) throw new RangeError("relation candidate budget");
  let best;
  for (let weights = 0; weights < candidates; weights++) {
    const counts = Array.from({length: training[0].rows.length + 1}, () => ({yes: 0, n: 0}));
    const examples = training.map(({query, rows, outcome}) => ({
      bucket: counts[voteCount(rows, weights)], y: outcome ^ effect(query, weights),
    }));
    for (const {bucket, y} of examples) {
      bucket.yes += y;
      bucket.n++;
    }
    const loss = -examples.reduce((n, {bucket, y}) => {
      const p = (bucket.yes - y + 1) / (bucket.n + 1);
      return n + Math.log(y ? p : 1 - p);
    }, 0) / examples.length;
    if (!best || loss < best.loss) best = {weights, counts, loss};
  }
  const predictVotes = (query, votes) => {
    const {yes, n} = best.counts[votes];
    const p = (yes + 1) / (n + 2);
    return effect(query, best.weights) ? 1 - p : p;
  };
  return {selected: best.weights, candidates, trainingNll: best.loss,
    supportSize: training[0].rows.length,
    predict: (query, rows) => predictVotes(query, voteCount(rows, best.weights)),
    predictVotes,
    vote({x, y}) {
      if (y !== 0 && y !== 1) throw new RangeError("complete binary outcomes required");
      return y ^ effect(x, best.weights);
    }};
}
